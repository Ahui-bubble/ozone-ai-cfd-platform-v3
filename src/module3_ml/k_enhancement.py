# -*- coding: utf-8 -*-
"""
模块3: 催化剂 / 颗粒堆积 / 气泡尺度 对表观 k 的倍率。

基准工况 (三项倍率均为 1):
    负载型金属氧化物 + 固定床 2-5 mm + 微米气泡
模块2 给出的 k1/k2 视为该基准下的表观常数。

强化公式:
    f = clip(f_cat) * clip(f_pack) * clip(f_bubble)
    k_eff = k_base * f
    其中 clip 单因子到 [F_MIN, F_MAX], 乘积再到 [F_PROD_MIN, F_PROD_MAX]。

若文献抽出相对臭氧单独氧化的比值 r, 则先除以基准档中位值再写入分档表,
保证界面默认档仍对应 f=1。
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

from common.paths import K_FACTOR_BINS_JSON

F_MIN, F_MAX = 0.40, 5.0
F_PROD_MIN, F_PROD_MAX = 0.30, 8.0

# (界面中文, bin_id)
CATALYST_OPTIONS: List[Tuple[str, str]] = [
    ("负载型金属氧化物", "metal_oxide"),
    ("Mn-Ce/Al2O3", "mn_ce_al2o3"),
    ("单原子 Mn-N-C", "single_atom_mn"),
    ("单原子 Fe-N-C", "single_atom_fe"),
    ("活性炭", "activated_carbon"),
    ("无催化剂", "none"),
]
PACKING_OPTIONS: List[Tuple[str, str]] = [
    ("固定床 2-5 mm", "packed_2_5mm"),
    ("固定床 1-3 mm", "packed_1_3mm"),
    ("固定床 5-10 mm", "packed_5_10mm"),
    ("浆态/悬浮", "slurry"),
    ("无堆积(空塔)", "none_empty"),
]
BUBBLE_OPTIONS: List[Tuple[str, str]] = [
    ("微米气泡 (1-100 μm)", "micro"),
    ("纳米气泡 (<1 μm)", "nano"),
    ("常规鼓泡 (>100 μm)", "milli"),
]

DEFAULT_CATALYST = "metal_oxide"
DEFAULT_PACKING = "packed_2_5mm"
DEFAULT_BUBBLE = "micro"

DEFAULT_BINS = {
    "catalyst": {
        "metal_oxide": 1.00,
        "mn_ce_al2o3": 1.35,
        "single_atom_mn": 1.55,
        "single_atom_fe": 1.45,
        "activated_carbon": 0.85,
        "none": 0.45,
    },
    "packing": {
        "packed_2_5mm": 1.00,
        "packed_1_3mm": 1.15,
        "packed_5_10mm": 0.92,
        "slurry": 0.90,
        "none_empty": 0.70,
    },
    "bubble": {
        "micro": 1.00,
        "nano": 1.40,
        "milli": 0.65,
    },
}


def clip_factor(x: float, lo: float = F_MIN, hi: float = F_MAX) -> float:
    return max(lo, min(hi, float(x)))


def load_bins() -> Dict[str, Dict[str, float]]:
    data = {k: dict(v) for k, v in DEFAULT_BINS.items()}
    if K_FACTOR_BINS_JSON.exists():
        try:
            extra = json.loads(K_FACTOR_BINS_JSON.read_text(encoding="utf-8"))
            for tech in ("catalyst", "packing", "bubble"):
                if isinstance(extra.get(tech), dict):
                    for key, val in extra[tech].items():
                        try:
                            data[tech][str(key)] = float(val)
                        except (TypeError, ValueError):
                            continue
        except Exception:
            pass
    return data


def label_of(options: List[Tuple[str, str]], bin_id: str) -> str:
    for zh, bid in options:
        if bid == bin_id:
            return zh
    return bin_id


def classify_catalyst(text: str) -> str:
    s = (text or "").lower().replace("–", "-").replace("—", "-")
    if any(k in s for k in ("single-atom mn", "single atom mn", "mn-n4", "mn−n4", "mncn4")):
        return "single_atom_mn"
    if any(k in s for k in ("single-atom fe", "single atom fe", "fe-n", "fe−n")):
        return "single_atom_fe"
    if "mn-ce" in s or "mnce" in s or "mn/ce" in s:
        return "mn_ce_al2o3"
    if "activated carbon" in s or "活性炭" in s:
        return "activated_carbon"
    if any(k in s for k in ("no catalyst", "ozone alone", "ozonation only", "无催化剂")):
        return "none"
    return "metal_oxide"


def classify_packing(particle_d_mm: Optional[float], text: str = "") -> str:
    s = (text or "").lower()
    if particle_d_mm is not None:
        d = float(particle_d_mm)
        if d <= 3.0:
            return "packed_1_3mm"
        if d <= 5.0:
            return "packed_2_5mm"
        return "packed_5_10mm"
    if "slurry" in s or "suspension" in s or "浆" in s:
        return "slurry"
    if "empty" in s or "bubble column" in s or "空塔" in s:
        return "none_empty"
    if "5-10" in s or "5–10" in s:
        return "packed_5_10mm"
    if "1-3" in s or "1–3" in s:
        return "packed_1_3mm"
    return "packed_2_5mm"


def classify_bubble(d_um: Optional[float], text: str = "") -> str:
    s = (text or "").lower()
    if d_um is not None:
        d = float(d_um)
        if d < 1.0:
            return "nano"
        if d <= 100.0:
            return "micro"
        return "milli"
    if "nano" in s or "纳米" in s:
        return "nano"
    if "milli" in s or "coarse" in s or "常规" in s:
        return "milli"
    return "micro"


def ratio_from_removal(r_o3: Optional[float], r_enh: Optional[float]) -> Optional[float]:
    """一级反应、同时刻: k_enh/k_o3 = ln(1-R_enh)/ln(1-R_o3)。百分数或 0-1 均可。"""
    if r_o3 is None or r_enh is None:
        return None
    a, b = float(r_o3), float(r_enh)
    if a > 1.5:
        a /= 100.0
    if b > 1.5:
        b /= 100.0
    a = min(max(a, 1e-4), 0.999)
    b = min(max(b, 1e-4), 0.999)
    den = np_log(1.0 - a)
    if abs(den) < 1e-12:
        return None
    return float(np_log(1.0 - b) / den)


def np_log(x: float) -> float:
    import math
    return math.log(x)


def compute_scale(catalyst_bin: str, packing_bin: str, bubble_bin: str) -> Dict:
    bins = load_bins()
    f_cat = clip_factor(bins["catalyst"].get(catalyst_bin, 1.0))
    f_pack = clip_factor(bins["packing"].get(packing_bin, 1.0))
    f_bubble = clip_factor(bins["bubble"].get(bubble_bin, 1.0))
    prod = clip_factor(f_cat * f_pack * f_bubble, F_PROD_MIN, F_PROD_MAX)
    return {
        "catalyst_bin": catalyst_bin,
        "packing_bin": packing_bin,
        "bubble_bin": bubble_bin,
        "catalyst_label": label_of(CATALYST_OPTIONS, catalyst_bin),
        "packing_label": label_of(PACKING_OPTIONS, packing_bin),
        "bubble_label": label_of(BUBBLE_OPTIONS, bubble_bin),
        "f_catalyst": round(f_cat, 4),
        "f_packing": round(f_pack, 4),
        "f_bubble": round(f_bubble, 4),
        "k_scale": round(prod, 4),
        "formula": (
            f"k_eff = k_base × {f_cat:.3f} × {f_pack:.3f} × {f_bubble:.3f} "
            f"= k_base × {prod:.3f}"
        ),
    }


def enhance_k(k1: float, k2: float, catalyst_bin: str, packing_bin: str,
              bubble_bin: str) -> Dict:
    info = compute_scale(catalyst_bin, packing_bin, bubble_bin)
    scale = info["k_scale"]
    info["k1_base"] = float(k1)
    info["k2_base"] = float(k2)
    info["k1_eff"] = float(k1) * scale
    info["k2_eff"] = float(k2) * scale
    return info


def mean_base_k(pollutants: List[Dict], industry_id: str = "") -> Tuple[float, float]:
    """设计用 k: 本次污染物按 COD 贡献加权的 k1/k2; 缺测用酚基准。"""
    from common.paths import KINETICS_FILLED_CSV
    path = KINETICS_FILLED_CSV
    k1_ph, k2_ph = 0.071, 0.02662
    if not pollutants:
        return k1_ph, k2_ph
    df = None
    if path.exists():
        try:
            import pandas as pd
            df = pd.read_csv(path)
            df["k1"] = pd.to_numeric(df["k1"], errors="coerce")
            df["k2"] = pd.to_numeric(df["k2"], errors="coerce")
        except Exception:
            df = None
    num1 = num2 = den = 0.0
    iid = str(industry_id or "")
    for p in pollutants:
        w = float(p.get("concentration") or 0.0) * float(p.get("thod") or 1.0)
        if w <= 0:
            continue
        k1, k2 = k1_ph, k2_ph
        en = str(p.get("en") or "")
        if df is not None and en and "pollutant" in df.columns:
            hit = df[df["pollutant"].astype(str) == en]
            if iid and "industry_id" in hit.columns:
                same = hit[hit["industry_id"].astype(str) == iid]
                if not same.empty:
                    hit = same
            hit = hit.dropna(subset=["k1", "k2"])
            if not hit.empty:
                k1 = float(hit["k1"].median())
                k2 = float(hit["k2"].median())
        num1 += w * k1
        num2 += w * k2
        den += w
    if den <= 0:
        return k1_ph, k2_ph
    return float(num1 / den), float(num2 / den)
