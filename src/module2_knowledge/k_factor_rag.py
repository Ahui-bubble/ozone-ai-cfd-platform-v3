# -*- coding: utf-8 -*-
"""k 值强化 RAG: 按催化剂 / 堆积 / 气泡分档检索文献条目, 供报告调用。"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from common.paths import K_FACTOR_RAG_CSV
from module3_ml.k_enhancement import (
    classify_bubble, classify_catalyst, classify_packing, compute_scale,
)

FALLBACK = [
    {
        "tech": "catalyst",
        "title": "Catalytic ozonation of atenolol by Mn-Ce@Al2O3",
        "doi": "",
        "year": 2023,
        "catalyst_bin": "mn_ce_al2o3",
        "packing_bin": "packed_2_5mm",
        "bubble_bin": "micro",
        "pollutant": "atenolol",
        "k_ratio": 1.35,
        "evidence": "Mn-Ce/Al2O3 催化臭氧相对单独臭氧可明显提高表观一级速率常数。",
        "rag_text": "Mn-Ce/Al2O3 催化臭氧氧化阿替洛尔, 表观 k 相对基准金属氧化物约 1.3 倍。",
    },
    {
        "tech": "catalyst",
        "title": "Single-atom Fe-Nx-C catalytic ozonation",
        "doi": "",
        "year": 2019,
        "catalyst_bin": "single_atom_fe",
        "packing_bin": "slurry",
        "bubble_bin": "micro",
        "pollutant": "",
        "k_ratio": 1.45,
        "evidence": "单原子 Fe-N-C 位点促进臭氧分解为 ·OH。",
        "rag_text": "单原子 Fe-N-C 催化剂强化臭氧分解, 表观 k 相对负载型氧化物约 1.4 倍。",
    },
    {
        "tech": "bubble",
        "title": "Ozone microbubble / nanobubble mass transfer",
        "doi": "",
        "year": 2025,
        "catalyst_bin": "metal_oxide",
        "packing_bin": "none_empty",
        "bubble_bin": "nano",
        "pollutant": "",
        "k_ratio": 1.40,
        "evidence": "微纳米气泡提高气液比表面积与停留, 传质系数 kLa 增大。",
        "rag_text": "纳米气泡相对微米气泡可进一步提高臭氧利用率, 表观 k 约 1.4 倍; 常规大气泡则低于微米气泡。",
    },
    {
        "tech": "packing",
        "title": "Packed-bed particle size and catalytic ozone contact",
        "doi": "",
        "year": 2021,
        "catalyst_bin": "metal_oxide",
        "packing_bin": "packed_1_3mm",
        "bubble_bin": "micro",
        "pollutant": "",
        "k_ratio": 1.15,
        "evidence": "粒径减小则比表面积增大, 气液固接触改善, 压降上升。",
        "rag_text": "固定床 1-3 mm 相对 2-5 mm 基准, 接触效率提高, 表观 k 约 1.15 倍; 空塔无堆积则偏低。",
    },
]


def _load_df() -> pd.DataFrame:
    if K_FACTOR_RAG_CSV.exists():
        try:
            df = pd.read_csv(K_FACTOR_RAG_CSV)
            if not df.empty:
                return df
        except Exception:
            pass
    return pd.DataFrame(FALLBACK)


def search_k_rag(
    catalyst_bin: str,
    packing_bin: str,
    bubble_bin: str,
    pollutants: Optional[List[Dict]] = None,
    top_n: int = 8,
) -> str:
    """按分档与污染物名打分, 返回写入 Prompt 的 RAG 文本。"""
    info = compute_scale(catalyst_bin, packing_bin, bubble_bin)
    df = _load_df()
    names = []
    for p in pollutants or []:
        names.append(str(p.get("en") or "").lower())
        names.append(str(p.get("name") or "").lower())
    names = [x for x in names if x]

    skip_kw = (
        "光热", "储热", "白腐", "真菌", "photothermal", "white-rot",
        "white rot", "粉末堆积", "制药粉末", "储热填料", "fungi",
    )
    scored = []
    for _, row in df.iterrows():
        blob = " ".join(str(row.get(c) or "") for c in
                        ("title", "pollutant", "evidence", "rag_text")).lower()
        if any(k.lower() in blob for k in skip_kw):
            continue
        try:
            kr = float(row.get("k_ratio") or 0)
        except (TypeError, ValueError):
            kr = 0.0
        if kr <= 0:
            continue
        score = 0
        if str(row.get("catalyst_bin") or "") == catalyst_bin:
            score += 3
        if str(row.get("packing_bin") or "") == packing_bin:
            score += 3
        if str(row.get("bubble_bin") or "") == bubble_bin:
            score += 3
        if any(n and n in blob for n in names):
            score += 2
        score += 1
        if score <= 1:
            continue
        scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    hits = scored[:top_n]
    lines = [
        f"技术倍率: {info['formula']}",
        f"催化剂={info['catalyst_label']} (f={info['f_catalyst']:.3f}); "
        f"堆积={info['packing_label']} (f={info['f_packing']:.3f}); "
        f"气泡={info['bubble_label']} (f={info['f_bubble']:.3f})。",
        "模块2 的 k 为基准工况表观常数; 模块3 用 k_eff=k_base×f 计算浓度。",
        f"[检索命中 {len(hits)} 条]",
    ]
    if not hits:
        for row in FALLBACK:
            if str(row.get("catalyst_bin") or "") not in (catalyst_bin, "") and \
               str(row.get("packing_bin") or "") not in (packing_bin, "") and \
               str(row.get("bubble_bin") or "") not in (bubble_bin, ""):
                continue
            pol = str(row.get("pollutant") or "").lower()
            if pol and names and not any(pol in n or n in pol for n in names):
                continue
            lines.append(f"- ({row['tech']}) {row['rag_text']}")
        return "\n".join(lines)
    for score, row in hits:
        tech = row.get("tech") or ""
        title = str(row.get("title") or "")[:120]
        doi = row.get("doi") or ""
        ev = str(row.get("rag_text") or row.get("evidence") or "").strip()
        kr = row.get("k_ratio")
        try:
            kr_s = f", k比={float(kr):.2f}" if kr not in (None, "") else ""
        except (TypeError, ValueError):
            kr_s = ""
        extra = f" DOI:{doi}" if doi else ""
        lines.append(f"- [{tech}{kr_s}] {title}{extra}. {ev}")
    return "\n".join(lines)


def bins_from_text(catalyst: str, packing: str, bubble: str) -> Dict[str, str]:
    return {
        "catalyst_bin": classify_catalyst(catalyst),
        "packing_bin": classify_packing(None, packing),
        "bubble_bin": classify_bubble(None, bubble),
    }
