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
from module3_ml.crn_ode_solver import (
    invert_k_tanks_in_series, tanks_in_series_removal,
)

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
    """按公示公式 R=1-(1+k1·HRT/N)^(-N) 反推所需 k1。单位 1/min、min。"""
    target = min(max(float(target_removal), 0.05), TARGET_MAX)
    alpha = max(float(alpha_k2), 1e-6)
    scale = max(float(k_scale), 1e-6)
    k_eff = invert_k_tanks_in_series(hrt_min, n_cstr, target)
    k1 = k_eff / scale
    achieved = tanks_in_series_removal(k_eff, hrt_min, n_cstr)
    reachable = k1 <= K1_HI + 1e-9 and achieved + 1e-4 >= target
    if k1 > K1_HI:
        k1 = K1_HI
        k_eff = k1 * scale
        achieved = tanks_in_series_removal(k_eff, hrt_min, n_cstr)
        reachable = achieved + 1e-4 >= target
    return {
        "k1_required": float(k1),
        "k2_required": float(k1 * alpha),
        "k1_eff_required": float(k_eff),
        "k2_eff_required": float(k_eff * alpha),
        "achieved_removal": float(achieved),
        "target_removal": target,
        "reachable": bool(reachable),
        "alpha_k2": alpha,
        "formula": "R = 1 - (1 + k1·HRT/N)^(-N)",
        "k_unit": "1/min",
        "hrt_unit": "min",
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
    catalog_ens: Optional[Sequence[str]] = None,
) -> Tuple[Dict, List[Dict]]:
    """先限本次设计污染物, 再限同行业, 再按 |k-所需k| 最小选取。"""
    df = load_kinetics()
    ens = [str(x) for x in (pollutant_ens or []) if x]
    allowed = [str(x) for x in (catalog_ens or ens) if x]
    k1_req = float(k1_required)
    iid = str(industry_id or "")

    pool = df.iloc[0:0]
    if ens:
        pool = df[df["pollutant"].astype(str).isin(ens)]
        if iid:
            same = pool[pool["industry_id"].astype(str) == iid]
            if not same.empty:
                pool = same
    if pool.empty and iid:
        cat = set(allowed) if allowed else set(ens)
        if cat:
            pool = df[(df["industry_id"].astype(str) == iid)
                      & (df["pollutant"].astype(str).isin(cat))]
        else:
            pool = df[df["industry_id"].astype(str) == iid]

    selected = {
        "found": False, "k1": None, "k2": None, "n": 0,
        "pollutants": [], "pollutant": "",
        "sufficient": False, "k_ratio": None, "needed_scale": None,
    }
    if len(pool):
        tmp = pool.copy()
        tmp["_err"] = (tmp["k1"] - k1_req).abs()
        best = tmp.sort_values(["_err"]).iloc[0]
        k1s = float(best["k1"])
        selected = {
            "found": True,
            "k1": k1s,
            "k2": float(best["k2"]),
            "n": 1,
            "pollutant": str(best["pollutant"]),
            "pollutants": [str(best["pollutant"])],
            "industry_id": str(best.get("industry_id") or ""),
            "industry_zh": str(best.get("industry_zh") or ""),
            "sufficient": k1s + 1e-12 >= k1_req,
            "k_ratio": float(k1s / max(k1_req, 1e-9)),
            "needed_scale": float(k1_req / max(k1s, 1e-9)),
        }

    scope = df
    if allowed:
        scope = df[df["pollutant"].astype(str).isin(set(ens) | set(allowed))]
        if iid:
            scoped = scope[scope["industry_id"].astype(str) == iid]
            if not scoped.empty:
                scope = scoped
    elif ens:
        scope = df[df["pollutant"].astype(str).isin(ens)]

    matches = [
        _row_to_match(r, k1_req, industry_id, ens)
        for _, r in scope.iterrows()
    ]
    sel_name = selected.get("pollutant") or ""
    matches.sort(key=lambda m: (
        0 if m["pollutant"] == sel_name else 1,
        0 if m["same_pollutant"] else 1,
        0 if m["same_industry"] else 1,
        m["rel_err"],
    ))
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
    hydro: Optional[Dict] = None,
    catalog_ens: Optional[Sequence[str]] = None,
) -> Dict:
    """流量 + 目标去除率 -> 所需 k, 并匹配母体表。优先使用同一套推荐水力。"""
    if hydro is None:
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
        inv["k1_required"], industry_id=industry_id, pollutant_ens=ens,
        catalog_ens=catalog_ens if catalog_ens is not None else ens)

    selected_removal = None
    if selected.get("k1") is not None:
        k_eff = float(selected["k1"]) * float(k_scale)
        selected_removal = tanks_in_series_removal(
            k_eff, float(hydro["hrt_min"]), float(hydro["n_cstr"]))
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
    name = selected.get("pollutant") or "所选污染物"
    if selected.get("sufficient"):
        return (f"{name} 表中 k1={selected['k1']:.4f} 1/min, "
                f"已覆盖目标所需 {inv['k1_required']:.4f} 1/min。")
    return (f"达到 {tgt:.0f}% 约需 k1={inv['k1_required']:.4f} 1/min, "
            f"{name} 为 {selected['k1']:.4f} 1/min, "
            f"缺口约 {selected['needed_scale']:.2f} 倍。")
