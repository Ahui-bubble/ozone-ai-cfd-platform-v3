# -*- coding: utf-8 -*-
"""
模块2: 按目标去除率反推所需表观 k, 再到母体表匹配最接近的污染物。

流程:
    1. 模块1 按流量给出水力结构 (HRT / N), 不依赖 k
    2. 模块3 CRN 二分反推达到目标 COD 去除率所需的 k1 (k2 = alpha * k1)
    3. 与 kinetics_filled_all10 中所选污染物及同行业条目比较
"""

from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import KINETICS_FILLED_CSV, get_logger
from module3_ml.crn_ode_solver import solve_n_cstr

logger = get_logger("k_inverse")

ALPHA_K2 = 0.375
K1_LO = 1e-4
K1_HI = 5.0
TARGET_MAX = 0.995
N_BISECT = 28


@lru_cache(maxsize=1)
def load_kinetics() -> pd.DataFrame:
    if not KINETICS_FILLED_CSV.exists():
        raise FileNotFoundError(f"缺少母体 k 表: {KINETICS_FILLED_CSV}")
    df = pd.read_csv(KINETICS_FILLED_CSV)
    df["k1"] = pd.to_numeric(df["k1"], errors="coerce")
    df["k2"] = pd.to_numeric(df["k2"], errors="coerce")
    return df.dropna(subset=["k1", "k2"]).copy()


def _alpha_from_rows(hit: pd.DataFrame) -> float:
    if hit is None or hit.empty:
        return ALPHA_K2
    ratios = (hit["k2"] / hit["k1"].clip(lower=1e-9)).dropna()
    if ratios.empty:
        return ALPHA_K2
    return float(ratios.median())


def invert_required_k(
    hrt_min: float,
    n_cstr: float,
    initial_cod: float,
    target_removal: float,
    alpha_k2: float = ALPHA_K2,
    k_scale: float = 1.0,
) -> Dict:
    """二分 k1_base, 使 CRN 去除率接近目标值。k2 = alpha * k1。"""
    target = min(max(float(target_removal), 0.05), TARGET_MAX)
    cod = max(float(initial_cod), 1e-6)
    alpha = max(float(alpha_k2), 1e-6)
    scale = max(float(k_scale), 1e-6)

    def removal_at(k1: float) -> float:
        sol = solve_n_cstr(
            hrt_min=float(hrt_min), k1=float(k1), k2=float(k1) * alpha,
            initial_cod=cod, n_cstr=float(n_cstr), k_scale=scale)
        return float(sol["final_cod_removal_rate"])

    r_lo = removal_at(K1_LO)
    r_hi = removal_at(K1_HI)
    if r_hi < target - 1e-4:
        return {
            "k1_required": K1_HI,
            "k2_required": K1_HI * alpha,
            "k1_eff_required": K1_HI * scale,
            "k2_eff_required": K1_HI * alpha * scale,
            "achieved_removal": r_hi,
            "target_removal": target,
            "reachable": False,
            "alpha_k2": alpha,
        }
    if r_lo >= target:
        k1 = K1_LO
    else:
        lo, hi = K1_LO, K1_HI
        for _ in range(N_BISECT):
            mid = math.sqrt(lo * hi)
            if removal_at(mid) >= target:
                hi = mid
            else:
                lo = mid
        k1 = hi
    achieved = removal_at(k1)
    return {
        "k1_required": float(k1),
        "k2_required": float(k1 * alpha),
        "k1_eff_required": float(k1 * scale),
        "k2_eff_required": float(k1 * alpha * scale),
        "achieved_removal": float(achieved),
        "target_removal": target,
        "reachable": True,
        "alpha_k2": alpha,
    }


def _row_to_match(r: pd.Series, k1_req: float, industry_id: Optional[str],
                  ens: Sequence[str]) -> Dict:
    k1 = float(r["k1"])
    rel = abs(k1 - k1_req) / max(k1_req, 1e-9)
    en = str(r["pollutant"])
    iid = str(r.get("industry_id") or "")
    return {
        "industry_id": iid,
        "industry_zh": str(r.get("industry_zh") or ""),
        "pollutant": en,
        "cas": str(r.get("cas") or ""),
        "k1": k1,
        "k2": float(r["k2"]),
        "k_source": str(r.get("k_source") or ""),
        "rel_err": float(rel),
        "k_ratio": float(k1 / max(k1_req, 1e-9)),
        "same_industry": iid == (industry_id or ""),
        "same_pollutant": en in set(ens),
        "covers": k1 + 1e-12 >= k1_req,
    }


def match_catalog(
    k1_required: float,
    industry_id: Optional[str] = None,
    pollutant_ens: Optional[Sequence[str]] = None,
    top_n: int = 8,
) -> Tuple[Dict, List[Dict]]:
    df = load_kinetics()
    ens = [str(x) for x in (pollutant_ens or []) if x]
    hit = df[df["pollutant"].astype(str).isin(ens)] if ens else df.iloc[0:0]
    if industry_id and not hit.empty:
        same = hit[hit["industry_id"].astype(str) == str(industry_id)]
        if not same.empty:
            hit = same

    selected = {
        "found": bool(len(hit)),
        "k1": float(hit["k1"].mean()) if len(hit) else None,
        "k2": float(hit["k2"].mean()) if len(hit) else None,
        "n": int(len(hit)),
        "pollutants": sorted({str(x) for x in hit["pollutant"]}) if len(hit) else [],
    }
    if selected["k1"] is not None:
        selected["sufficient"] = selected["k1"] + 1e-12 >= float(k1_required)
        selected["k_ratio"] = float(selected["k1"] / max(k1_required, 1e-9))
        selected["needed_scale"] = float(k1_required / max(selected["k1"], 1e-9))
    else:
        selected["sufficient"] = False
        selected["k_ratio"] = None
        selected["needed_scale"] = None

    matches = [
        _row_to_match(r, float(k1_required), industry_id, ens)
        for _, r in df.iterrows()
    ]
    matches.sort(key=lambda m: (
        0 if m["same_pollutant"] else 1,
        0 if m["same_industry"] else 1,
        0 if m["covers"] else 1,
        m["rel_err"],
    ))
    # 去重: 同一污染物只留一条 (优先本行业)
    seen = set()
    uniq: List[Dict] = []
    for m in matches:
        if m["pollutant"] in seen:
            continue
        seen.add(m["pollutant"])
        uniq.append(m)
        if len(uniq) >= top_n:
            break
    return selected, uniq


def inverse_search_k(
    flow_tpd: float,
    initial_cod: float,
    target_removal: float,
    industry_id: str,
    pollutants: List[Dict],
    k_scale: float = 1.0,
) -> Dict:
    """流量 + 目标去除率 -> 所需 k, 并匹配母体表。"""
    from module1_cfd.cfd_ml import recommend_hydraulics

    hydro = recommend_hydraulics(float(flow_tpd))
    ens = [str(p.get("en") or "") for p in pollutants if p.get("en")]
    df = load_kinetics()
    hit = df[df["pollutant"].astype(str).isin(ens)] if ens else df.iloc[0:0]
    if industry_id and not hit.empty:
        same = hit[hit["industry_id"].astype(str) == str(industry_id)]
        if not same.empty:
            hit = same
    alpha = _alpha_from_rows(hit) if len(hit) else ALPHA_K2

    inv = invert_required_k(
        hrt_min=float(hydro["hrt_min"]),
        n_cstr=float(hydro["n_cstr"]),
        initial_cod=float(initial_cod),
        target_removal=float(target_removal),
        alpha_k2=alpha,
        k_scale=float(k_scale),
    )
    selected, matches = match_catalog(
        inv["k1_required"], industry_id=industry_id, pollutant_ens=ens)

    selected_removal = None
    if selected.get("k1"):
        sol = solve_n_cstr(
            hrt_min=float(hydro["hrt_min"]),
            k1=float(selected["k1"]),
            k2=float(selected["k2"]),
            initial_cod=max(float(initial_cod), 1e-6),
            n_cstr=float(hydro["n_cstr"]),
            k_scale=float(k_scale),
        )
        selected_removal = float(sol["final_cod_removal_rate"])
    selected["achieved_removal"] = selected_removal

    note = _build_note(inv, selected)
    return {
        "hydro": hydro,
        **inv,
        "selected": selected,
        "matches": matches,
        "note": note,
        "k_scale": float(k_scale),
        "industry_id": industry_id,
    }


def _build_note(inv: Dict, selected: Dict) -> str:
    tgt = inv["target_removal"] * 100.0
    if not inv["reachable"]:
        return (f"当前水力 HRT 下即使 k1={K1_HI:.2f} 1/min "
                f"也只能达到 {inv['achieved_removal']*100:.1f}%, "
                f"低于目标 {tgt:.0f}%。")
    if not selected.get("found"):
        return (f"达到 {tgt:.0f}% 去除率约需 k1={inv['k1_required']:.4f} 1/min, "
                f"母体表中未找到所选污染物。")
    if selected.get("sufficient"):
        return (f"所选污染物表中 k1={selected['k1']:.4f} 1/min, "
                f"已覆盖目标所需 {inv['k1_required']:.4f} 1/min。")
    return (f"达到 {tgt:.0f}% 约需 k1={inv['k1_required']:.4f} 1/min, "
            f"所选污染物均值 {selected['k1']:.4f} 1/min, "
            f"缺口约 {selected['needed_scale']:.2f} 倍。")
