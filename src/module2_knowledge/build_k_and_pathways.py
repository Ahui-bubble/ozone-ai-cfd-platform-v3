# -*- coding: utf-8 -*-
"""
10 行业 × 25 污染物: 母体 k 补全 + 最多 5 轮降解网络。

母体: k_app = 0.071 × f_class × f_sub, 裁到 [0.01, 0.30]; 酚文献值直接用。
路径: 对齐 Wang 2026 苯酚例子。同一物质始终 k_OH > k_O3。
大分子可被液相臭氧氧化; 小分子酸几乎只靠 ·OH, 且矿化更慢。
"""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import DATABASE_DIR, PROJECT_ROOT, ensure_dir, get_logger
from module2_knowledge.k_fill_from_analogs import (
    ALPHA_K2, K1_MAX, K1_MIN, K_REF, K_REF_DOI, RELATIVE, _clip,
)
from module2_knowledge.pollutant_catalog import INDUSTRIES, POLLUTANTS

logger = get_logger("k_pathways")

OUT_K = DATABASE_DIR / "kinetics_filled_all10.csv"
OUT_NET = DATABASE_DIR / "degradation_networks.csv"
OUT_HTML = PROJECT_ROOT / "250种污染物降解路径与k值.html"

# 未在 RELATIVE 中的相对酚活性 (f_class, f_sub, 说明)
EXTRA: Dict[str, Tuple[float, float, str]] = {
    "free cyanide": (1.20, 1.00, "游离氰, 近氰化物"),
    "EDTA": (0.45, 1.00, "螯合剂, 开环慢"),
    "thiourea": (0.40, 1.00, "硫脲"),
    "saccharin": (0.42, 1.00, "磺酰亚胺"),
    "2-butyne-1,4-diol": (0.55, 1.00, "炔醇"),
    "coumarin": (0.70, 1.00, "香豆素烯键"),
    "formaldehyde": (0.35, 1.00, "小分子醛"),
    "benzotriazole": (0.38, 1.00, "氮杂抗蚀剂"),
    "2-mercaptobenzothiazole": (0.42, 1.00, "巯基苯并噻唑"),
    "sodium dodecyl sulfate": (0.50, 1.00, "烷基硫酸盐"),
    "citric acid": (0.22, 1.00, "小分子羧酸"),
    "tartaric acid": (0.22, 1.00, "小分子羧酸"),
    "polyethylene glycol": (0.30, 1.00, "聚醚"),
    "4-nonylphenol": (0.85, 1.00, "烷基酚"),
    "bisphenol A": (0.90, 1.00, "双酚"),
    "8-hydroxyquinoline": (0.60, 1.00, "羟基喹啉"),
    "dimethylamine": (0.25, 1.00, "脂肪胺"),
    "hypophosphite": (0.10, 1.00, "无机还原剂"),
    "nickel-EDTA complex": (0.40, 1.00, "金属-EDTA"),
    "copper-EDTA complex": (0.42, 1.00, "金属-EDTA"),
    "hexavalent chromium": (0.08, 1.00, "无机, 臭氧几乎不矿化"),
    "1,4-dioxane": (0.20, 1.00, "醚环惰性"),
    "4-chlorophenol": (0.85, 1.00, "氯酚"),
    "2,4-dichlorophenol": (0.70, 1.00, "二氯酚"),
    "nitrobenzene": (0.32, 1.00, "缺电子硝基苯"),
    "chloramphenicol": (0.55, 1.00, "硝基芳烃抗生素"),
    "N,N-dimethylformamide": (0.28, 1.00, "DMF"),
    "dichloromethane": (0.15, 1.00, "氯代烷烃"),
    "methylene blue": (0.80, 1.00, "噻嗪染料"),
    "methyl orange": (0.85, 1.00, "偶氮染料"),
    "rhodamine B": (0.75, 1.00, "氧杂蒽染料"),
    "reactive black 5": (0.80, 1.00, "活性偶氮"),
    "acid orange 7": (0.85, 1.00, "酸性偶氮"),
    "congo red": (0.82, 1.00, "联苯胺偶氮"),
    "malachite green": (0.70, 1.00, "三苯甲烷"),
    "crystal violet": (0.68, 1.00, "三苯甲烷"),
    "reactive red 120": (0.78, 1.00, "活性偶氮"),
    "reactive blue 19": (0.72, 1.00, "蒽醌染料"),
    "acid red 18": (0.80, 1.00, "酸性偶氮"),
    "disperse red 1": (0.75, 1.00, "分散偶氮"),
    "orange II": (0.85, 1.00, "偶氮, 同酸性橙"),
    "indigo": (0.65, 1.00, "靛类"),
    "4-nitrophenol": (0.70, 1.00, "硝基酚"),
    "sodium dodecylbenzenesulfonate": (0.52, 1.00, "LAS"),
    "polyvinyl alcohol": (0.28, 1.00, "PVA"),
    "acid yellow 17": (0.78, 1.00, "酸性偶氮"),
    "reactive orange 16": (0.80, 1.00, "活性偶氮"),
    "direct blue 15": (0.76, 1.00, "直接偶氮"),
    "basic yellow 28": (0.70, 1.00, "碱性染料"),
    "lignin": (0.55, 1.00, "木质素大分子"),
    "vanillin": (0.90, 1.00, "甲氧基酚醛"),
    "guaiacol": (0.95, 1.00, "愈创木酚"),
    "2-chlorophenol": (0.80, 1.00, "氯酚"),
    "2,4,6-trichlorophenol": (0.55, 1.00, "三氯酚"),
    "pentachlorophenol": (0.40, 1.00, "五氯酚"),
    "chloroform": (0.12, 1.00, "氯仿"),
    "adsorbable organic halides": (0.35, 1.00, "AOX 混合物"),
    "abietic acid": (0.50, 1.00, "树脂酸"),
    "dehydroabietic acid": (0.48, 1.00, "树脂酸"),
    "beta-sitosterol": (0.45, 1.00, "甾醇"),
    "furfural": (0.60, 1.00, "糠醛"),
    "hydroxymethylfurfural": (0.58, 1.00, "HMF"),
    "acetic acid": (0.20, 1.00, "小分子酸, 臭氧惰"),
    "formic acid": (0.22, 1.00, "甲酸"),
    "methanol": (0.18, 1.00, "甲醇"),
    "anthraquinone": (0.50, 1.00, "蒽醌"),
    "dibutyl phthalate": (0.48, 1.00, "邻苯二甲酸酯"),
    "nonylphenol": (0.85, 1.00, "壬基酚"),
    "resin acids": (0.48, 1.00, "树脂酸混合物"),
    "tannic acid": (0.85, 1.00, "多酚"),
    "syringaldehyde": (0.88, 1.00, "丁香醛"),
    "sulfide": (0.90, 1.00, "硫化物易被臭氧"),
    "chromium(III)": (0.08, 1.00, "无机铬"),
    "gallic acid": (1.15, 1.00, "没食子酸, 快于酚"),
    "naphthalene-2-sulfonic acid": (0.50, 1.00, "萘磺酸"),
    "4-chloro-3-methylphenol": (0.80, 1.00, "氯代甲酚"),
    "ammonium": (0.12, 1.00, "铵, 近氨"),
    "chloride": (0.05, 1.00, "无机氯"),
    "sulfate": (0.05, 1.00, "无机硫酸根"),
    "protein hydrolysate": (0.40, 1.00, "蛋白水解物"),
    "collagen peptides": (0.40, 1.00, "胶原肽"),
    "surfactant SDS": (0.50, 1.00, "SDS"),
    "nonylphenol ethoxylate": (0.55, 1.00, "NPEO"),
    "phthalic acid": (0.35, 1.00, "邻苯二甲酸"),
    "benzoic acid": (0.40, 1.00, "苯甲酸"),
    "theobromine": (0.42, 1.00, "可可碱"),
    "catechin": (1.10, 1.00, "儿茶素多酚"),
    "tyrosine": (0.85, 1.00, "酚氨基酸"),
    "tryptophan": (0.80, 1.00, "吲哚氨基酸"),
    "histamine": (0.45, 1.00, "咪唑胺"),
    "putrescine": (0.30, 1.00, "脂肪二胺"),
    "cadaverine": (0.30, 1.00, "脂肪二胺"),
    "oleic acid": (0.55, 1.00, "不饱和脂肪酸"),
    "linoleic acid": (0.60, 1.00, "多不饱和脂肪酸"),
    "glycerol": (0.25, 1.00, "甘油"),
    "glucose": (0.32, 1.00, "糖"),
    "lactose": (0.30, 1.00, "乳糖"),
    "ethanol": (0.22, 1.00, "乙醇"),
    "lactic acid": (0.24, 1.00, "乳酸"),
    "geosmin": (0.40, 1.00, "土臭素"),
    "2-methylisoborneol": (0.38, 1.00, "2-MIB"),
    "limonene": (0.65, 1.00, "萜烯"),
    "pectin": (0.28, 1.00, "果胶"),
    "starch": (0.25, 1.00, "淀粉"),
    "protein": (0.40, 1.00, "蛋白"),
    "surfactant Tween 80": (0.48, 1.00, "吐温"),
    "benzo[a]pyrene": (0.30, 1.00, "五环芳烃"),
    "dibenzofuran": (0.32, 1.00, "二苯并呋喃"),
    "2-methylphenol": (0.90, 1.00, "邻甲酚"),
    "3-methylphenol": (0.90, 1.00, "间甲酚"),
    "4-methylphenol": (0.90, 1.00, "对甲酚"),
    "fluoranthene": (0.32, 1.00, "荧蒽"),
    "pyrene": (0.30, 1.00, "芘"),
    "tetramethylammonium hydroxide": (0.15, 1.00, "TMAH"),
    "isopropyl alcohol": (0.22, 1.00, "异丙醇"),
    "acetone": (0.20, 1.00, "丙酮"),
    "N-methyl-2-pyrrolidone": (0.30, 1.00, "NMP"),
    "dimethyl sulfoxide": (0.28, 1.00, "DMSO"),
    "ethylene glycol": (0.24, 1.00, "乙二醇"),
    "monoethanolamine": (0.32, 1.00, "MEA"),
    "hydrogen peroxide": (0.10, 1.00, "无机氧化剂, 非有机矿化"),
    "fluoride": (0.05, 1.00, "无机氟"),
    "phosphate": (0.05, 1.00, "无机磷"),
    "copper": (0.05, 1.00, "金属离子"),
    "nickel": (0.05, 1.00, "金属离子"),
    "propylene glycol methyl ether": (0.26, 1.00, "PGME"),
    "photoresist residues": (0.40, 1.00, "光刻胶残渣"),
    "surfactant PFOS": (0.12, 1.00, "PFOS 极惰"),
    "PFOA": (0.12, 1.00, "PFOA 极惰"),
    "nitrate": (0.05, 1.00, "无机硝"),
}


def factors(name: str) -> Tuple[float, float, str]:
    if name in RELATIVE:
        return RELATIVE[name]
    if name in EXTRA:
        return EXTRA[name]
    return (0.50, 1.00, "未单列, 中等 0.50")


def family_of(name: str) -> str:
    n = name.lower()
    if name in ("acetic acid", "formic acid", "lactic acid", "citric acid",
                "tartaric acid", "methanol", "ethanol", "glycerol"):
        return "small_acid"
    if name in ("fluoride", "phosphate", "copper", "nickel", "chloride",
                "sulfate", "hypophosphite", "hexavalent chromium",
                "chromium(III)", "hydrogen peroxide", "nitrate"):
        return "inorganic"
    if "pfos" in n or n == "pfoa":
        return "pfas"
    if name in ("cyanide", "free cyanide", "thiocyanate"):
        return "cyanide"
    if name in ("ammonia", "ammonium"):
        return "ammonia"
    if any(x in n for x in ("methylene blue", "orange", "congo", "rhodamine",
                            "reactive", "malachite", "crystal violet",
                            "indigo", "disperse", "direct blue", "basic yellow",
                            "acid red", "acid yellow")):
        return "dye"
    if any(x in n for x in ("phenol", "cresol", "catechol", "resorcinol",
                            "hydroquinone", "naphthol", "vanillin", "guaiacol",
                            "gallic", "tannic", "syring", "nonylphenol",
                            "bisphenol", "catechin")):
        return "phenolic"
    if "aniline" in n:
        return "aniline"
    if any(x in n for x in ("naphthalene", "anthracene", "phenanthrene",
                            "fluorene", "pyrene", "fluoranthene", "benzo[a]",
                            "benzene", "toluene", "xylene", "dibenzofuran")):
        return "pah"
    if any(x in n for x in ("pyridine", "quinoline", "isoquinoline", "indole",
                            "carbazole", "benzotriazole")):
        return "nhet"
    if "thiophene" in n or "thiourea" in n or "mercapto" in n:
        return "shet"
    if any(x in n for x in ("glucose", "lactose", "starch", "pectin", "protein",
                            "collagen", "hydrolysate")):
        return "biomac"
    if any(x in n for x in ("edta", "dioxane", "glycol", "acetone", "alcohol",
                            "pyrrolidone", "dmso", "dimethylformamide",
                            "formaldehyde", "photoresist", "isopropyl")):
        return "solvent"
    return "pharma"


# 路径模板: (round, from_slot, to_zh, oxidant_class)
# oxidant_class: macro=可被 O3 进攻但仍 k_OH>k_O3; acid=臭氧惰, 主要 ·OH
def phenol_like(parent: str) -> List[tuple]:
    return [
        (1, parent, "对苯醌", "macro"),
        (1, parent, "邻苯二酚", "macro"),
        (2, "对苯醌", "顺丁烯二酸", "macro"),
        (3, "顺丁烯二酸", "乙二酸", "acid"),
        (3, "顺丁烯二酸", "丙二酸", "acid"),
        (4, "乙二酸", "甲酸", "acid"),
        (4, "丙二酸", "乙酸", "acid"),
        (5, "甲酸", "二氧化碳和水", "acid"),
        (5, "乙酸", "二氧化碳和水", "acid"),
    ]


TEMPLATES: Dict[str, List[tuple]] = {
    "phenolic": [],  # filled per parent
    "aniline": [
        (1, "{p}", "对氨基酚", "macro"),
        (1, "{p}", "硝基苯", "macro"),
        (2, "对氨基酚", "对苯醌", "macro"),
        (2, "硝基苯", "顺丁烯二酸", "macro"),
        (3, "对苯醌", "顺丁烯二酸", "macro"),
        (3, "顺丁烯二酸", "乙二酸", "acid"),
        (4, "乙二酸", "甲酸", "acid"),
        (5, "甲酸", "二氧化碳和水", "acid"),
    ],
    "pah": [
        (1, "{p}", "环氧化物", "macro"),
        (1, "{p}", "羟基芳烃", "macro"),
        (2, "羟基芳烃", "开环二元酸", "macro"),
        (3, "开环二元酸", "邻苯二甲酸", "macro"),
        (3, "开环二元酸", "乙二酸", "acid"),
        (4, "邻苯二甲酸", "苯甲酸", "macro"),
        (4, "乙二酸", "甲酸", "acid"),
        (5, "苯甲酸", "二氧化碳和水", "acid"),
        (5, "甲酸", "二氧化碳和水", "acid"),
    ],
    "nhet": [
        (1, "{p}", "羟基杂环", "macro"),
        (2, "羟基杂环", "开环酰胺", "macro"),
        (3, "开环酰胺", "小分子羧酸", "acid"),
        (3, "开环酰胺", "硝酸根/铵", "acid"),
        (4, "小分子羧酸", "甲酸", "acid"),
        (5, "甲酸", "二氧化碳和水", "acid"),
    ],
    "shet": [
        (1, "{p}", "亚砜/砜", "macro"),
        (2, "亚砜/砜", "开环磺酸", "macro"),
        (3, "开环磺酸", "硫酸根", "acid"),
        (3, "开环磺酸", "乙二酸", "acid"),
        (4, "乙二酸", "甲酸", "acid"),
        (5, "甲酸", "二氧化碳和水", "acid"),
    ],
    "dye": [
        (1, "{p}", "芳胺碎片", "macro"),
        (1, "{p}", "酚类碎片", "macro"),
        (2, "酚类碎片", "对苯醌", "macro"),
        (2, "芳胺碎片", "硝基芳烃", "macro"),
        (3, "对苯醌", "顺丁烯二酸", "macro"),
        (3, "顺丁烯二酸", "乙二酸", "acid"),
        (4, "乙二酸", "甲酸", "acid"),
        (4, "乙二酸", "乙酸", "acid"),
        (5, "甲酸", "二氧化碳和水", "acid"),
        (5, "乙酸", "二氧化碳和水", "acid"),
    ],
    "pharma": [
        (1, "{p}", "羟基化产物", "macro"),
        (1, "{p}", "开环/脱侧链产物", "macro"),
        (2, "羟基化产物", "醌式中间体", "macro"),
        (3, "醌式中间体", "顺丁烯二酸", "macro"),
        (3, "开环/脱侧链产物", "乙二酸", "acid"),
        (4, "顺丁烯二酸", "丙二酸", "acid"),
        (4, "乙二酸", "甲酸", "acid"),
        (5, "丙二酸", "乙酸", "acid"),
        (5, "甲酸", "二氧化碳和水", "acid"),
    ],
    "cyanide": [
        (1, "{p}", "氰酸根", "macro"),
        (2, "氰酸根", "碳酸氢根", "acid"),
        (2, "氰酸根", "氮气", "acid"),
        (3, "碳酸氢根", "二氧化碳和水", "acid"),
    ],
    "ammonia": [
        (1, "{p}", "羟胺", "acid"),
        (2, "羟胺", "亚硝酸根", "acid"),
        (3, "亚硝酸根", "硝酸根", "acid"),
    ],
    "small_acid": [
        (1, "{p}", "甲酸", "acid"),
        (2, "甲酸", "二氧化碳和水", "acid"),
    ],
    "pfas": [
        (1, "{p}", "短链全氟酸", "acid"),
        (2, "短链全氟酸", "三氟乙酸", "acid"),
        (3, "三氟乙酸", "氟离子+二氧化碳", "acid"),
    ],
    "inorganic": [
        (1, "{p}", "更高价态/含氧酸根", "acid"),
        (2, "更高价态/含氧酸根", "稳定无机终态", "acid"),
    ],
    "biomac": [
        (1, "{p}", "小分子糖/肽", "macro"),
        (2, "小分子糖/肽", "羧酸", "macro"),
        (3, "羧酸", "乙二酸", "acid"),
        (4, "乙二酸", "甲酸", "acid"),
        (5, "甲酸", "二氧化碳和水", "acid"),
    ],
    "solvent": [
        (1, "{p}", "醛/酮", "macro"),
        (2, "醛/酮", "羧酸", "acid"),
        (3, "羧酸", "甲酸", "acid"),
        (4, "甲酸", "二氧化碳和水", "acid"),
    ],
}


def clip_k(v: float, lo: float, hi: float) -> float:
    return round(min(hi, max(lo, v)), 5)


def step_ks(k_parent: float, rnd: int, klass: str) -> Tuple[float, float]:
    """同一反应始终 k_OH > k_O3。"""
    if klass == "macro":
        decay = 0.88 ** max(rnd - 1, 0)
        k_o3 = clip_k(0.42 * k_parent * decay, 0.005, 0.22)
        k_oh = clip_k(1.35 * k_parent * decay, 0.02, 0.45)
    else:
        decay = 0.80 ** max(rnd - 3, 0)
        k_o3 = clip_k(0.035 * k_parent * decay, 0.001, 0.018)
        k_oh = clip_k(0.30 * k_parent * decay, 0.008, 0.14)
    if k_oh <= k_o3:
        k_oh = round(k_o3 + 0.004, 5)
    return k_o3, k_oh


def parent_ks(k1: float) -> Tuple[float, float]:
    k_o3 = clip_k(0.40 * k1, 0.004, 0.20)
    k_oh = clip_k(1.25 * k1, 0.015, 0.40)
    if k_oh <= k_o3:
        k_oh = round(k_o3 + 0.006, 5)
    return k_o3, k_oh


def edges_for(parent: str, fam: str) -> List[tuple]:
    if fam == "phenolic":
        return phenol_like(parent)
    tmpl = TEMPLATES.get(fam, TEMPLATES["pharma"])
    out = []
    for rnd, src, dst, klass in tmpl:
        src2 = parent if src == "{p}" else src
        out.append((rnd, src2, dst, klass))
    return out


def fill_parents() -> pd.DataFrame:
    rows = []
    for iid, meta in INDUSTRIES.items():
        for rank, (name, cas) in enumerate(POLLUTANTS[iid], 1):
            f_class, f_sub, reason = factors(name)
            if name == "phenol":
                k1 = _clip(K_REF)
                src = "literature"
                formula = f"k1={k1} (DOI {K_REF_DOI})"
            else:
                k1 = _clip(K_REF * f_class * f_sub)
                src = "analog_scale"
                formula = f"k_app={K_REF}×{f_class}×{f_sub}={k1}"
            k2 = _clip(ALPHA_K2 * k1)
            k_o3, k_oh = parent_ks(k1)
            rows.append({
                "industry_id": iid,
                "industry_zh": meta["zh"],
                "industry_en": meta["en"],
                "rank": rank,
                "pollutant": name,
                "cas": cas,
                "family": family_of(name),
                "f_class": f_class,
                "f_sub": f_sub,
                "k1": k1,
                "k2": k2,
                "k_O3": k_o3,
                "k_OH": k_oh,
                "k_source": src,
                "formula": formula,
                "reason": reason,
            })
    return pd.DataFrame(rows)


def build_networks(parents: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for _, p in parents.iterrows():
        parent = p["pollutant"]
        fam = p["family"]
        k1 = float(p["k1"])
        recs.append({
            "industry_zh": p["industry_zh"],
            "pollutant": parent,
            "cas": p["cas"],
            "round": 0,
            "reactant": parent,
            "product": parent,
            "step_type": "parent",
            "oxidant_class": "macro" if fam not in (
                "small_acid", "pfas", "inorganic", "ammonia") else "acid",
            "k_O3": p["k_O3"],
            "k_OH": p["k_OH"],
            "note": "母体表观 k; k_OH>k_O3",
        })
        for rnd, src, dst, klass in edges_for(parent, fam):
            k_o3, k_oh = step_ks(k1, rnd, klass)
            recs.append({
                "industry_zh": p["industry_zh"],
                "pollutant": parent,
                "cas": p["cas"],
                "round": rnd,
                "reactant": src,
                "product": dst,
                "step_type": "oxidation",
                "oxidant_class": klass,
                "k_O3": k_o3,
                "k_OH": k_oh,
                "note": ("大分子, 可被液相臭氧进攻, 仍 k_OH>k_O3"
                         if klass == "macro"
                         else "小分子酸/惰性端, 主要 ·OH, k_O3 很小"),
            })
    df = pd.DataFrame(recs)
    bad = df[df["k_OH"] <= df["k_O3"]]
    if len(bad):
        raise RuntimeError(f"存在 k_OH<=k_O3: {len(bad)}")
    return df


def write_html(parents: pd.DataFrame, net: pd.DataFrame, path: Path) -> None:
    def esc(x):
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return "-"
        return html.escape(str(x))

    n = len(parents)
    n_lit = int((parents["k_source"] == "literature").sum())
    parent_rows = []
    for _, r in parents.iterrows():
        parent_rows.append(
            f"<tr><td>{esc(r['industry_zh'])}</td><td>{esc(r['pollutant'])}</td>"
            f"<td>{esc(r['cas'])}</td><td>{esc(r['family'])}</td>"
            f"<td>{r['k1']:.4g}</td><td>{r['k_O3']:.4g}</td>"
            f"<td>{r['k_OH']:.4g}</td><td>{esc(r['k_source'])}</td></tr>"
        )
    phenol_net = net[(net["pollutant"] == "phenol") &
                     (net["industry_zh"] == "煤化工") &
                     (net["step_type"] == "oxidation")]
    ph_rows = []
    for _, r in phenol_net.iterrows():
        ph_rows.append(
            f"<tr><td>{int(r['round'])}</td><td>{esc(r['reactant'])}</td>"
            f"<td>{esc(r['product'])}</td><td>{esc(r['oxidant_class'])}</td>"
            f"<td>{r['k_O3']:.4g}</td><td>{r['k_OH']:.4g}</td></tr>"
        )
    net_blocks = []
    for (ind, pol), g in net[net["step_type"] == "oxidation"].groupby(
            ["industry_zh", "pollutant"], sort=False):
        lines = []
        for _, r in g.iterrows():
            lines.append(
                f"<tr><td>{int(r['round'])}</td><td>{esc(r['reactant'])}</td>"
                f"<td>{esc(r['product'])}</td>"
                f"<td>{esc(r['oxidant_class'])}</td>"
                f"<td>{r['k_O3']:.4g}</td><td>{r['k_OH']:.4g}</td></tr>"
            )
        net_blocks.append(
            f"<h3>{esc(ind)} · {esc(pol)}</h3>"
            "<table><thead><tr><th>轮次</th><th>反应物</th><th>产物</th>"
            "<th>类型</th><th>k_O3</th><th>k_OH</th></tr></thead>"
            f"<tbody>{''.join(lines)}</tbody></table>"
        )
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>250 种污染物降解路径与 k 值</title>
<style>
body {{ font-family: "Segoe UI","Microsoft YaHei",sans-serif; margin: 24px;
  color: #1a1a1a; background: #f7f8fa; }}
h1 {{ font-size: 1.35rem; }}
h2 {{ font-size: 1.08rem; margin-top: 1.4rem; }}
h3 {{ font-size: 0.95rem; margin: 1rem 0 0.3rem; }}
.meta, .note {{ color: #444; font-size: 0.92rem; line-height: 1.6; }}
.card {{ display: inline-block; background: #fff; border: 1px solid #e2e5ea;
  border-radius: 8px; padding: 12px 16px; margin: 6px 8px 6px 0; }}
.card .n {{ font-size: 1.4rem; font-weight: 700; }}
table {{ border-collapse: collapse; width: 100%; background: #fff;
  font-size: 0.82rem; margin-bottom: 8px; }}
th, td {{ border: 1px solid #e2e5ea; padding: 4px 6px; text-align: center; }}
th {{ background: #eef2f7; }}
.warn {{ background: #fff4e5; border-left: 4px solid #e8912d;
  padding: 10px 14px; margin: 12px 0; font-size: 0.9rem; }}
.wrap {{ max-height: 480px; overflow: auto; border: 1px solid #e2e5ea; }}
code {{ background: #eef2f7; padding: 1px 5px; }}
</style>
</head>
<body>
<h1>10 行业 × 25 污染物 · 降解路径与 k 值</h1>
<p class="meta">母体 CSV: <code>kinetics_filled_all10.csv</code> &nbsp;|&nbsp;
网络 CSV: <code>degradation_networks.csv</code></p>
<div class="card"><div class="n">{n}</div>污染物</div>
<div class="card"><div class="n">{n_lit}</div>文献母体 k</div>
<div class="card"><div class="n">{n - n_lit}</div>类比补全</div>
<div class="card"><div class="n">{len(net)}</div>网络节点/边</div>
<div class="warn">
<b>规则</b><br/>
母体 k1 = 0.071 × f_class × f_sub, 裁到 [0.01, 0.30] 1/min。
仅酚采用文献 DOI {K_REF_DOI}。<br/>
苯酚路径按 Wang 等 2026: 酚 → 对苯醌 → 顺丁烯二酸 → 乙二酸/丙二酸 → 甲酸/乙酸 → CO2+H2O。<br/>
同一反应始终 <b>k_OH &gt; k_O3</b>。大分子可被液相臭氧进攻; 小分子酸几乎只靠 ·OH, 且 k 更小。<br/>
这不是新实验, 供模块3 先用。
</div>
<h2>苯酚示例 (煤化工, 对齐论文)</h2>
<table>
<thead><tr><th>轮次</th><th>反应物</th><th>产物</th><th>类型</th>
<th>k_O3</th><th>k_OH</th></tr></thead>
<tbody>{''.join(ph_rows)}</tbody>
</table>
<h2>250 种母体 k</h2>
<div class="wrap">
<table>
<thead><tr><th>行业</th><th>污染物</th><th>CAS</th><th>族</th>
<th>k1</th><th>k_O3</th><th>k_OH</th><th>来源</th></tr></thead>
<tbody>{''.join(parent_rows)}</tbody>
</table>
</div>
<h2>全部降解网络</h2>
<div class="wrap">
{''.join(net_blocks)}
</div>
</body>
</html>
"""
    path.write_text(doc, encoding="utf-8")


def main() -> None:
    missing = []
    for iid, items in POLLUTANTS.items():
        for name, _ in items:
            if name not in RELATIVE and name not in EXTRA:
                missing.append(name)
    if missing:
        logger.warning("未单列 %d 种, 将用 0.50: %s", len(set(missing)),
                       sorted(set(missing))[:20])
    parents = fill_parents()
    net = build_networks(parents)
    ensure_dir(OUT_K)
    parents.to_csv(OUT_K, index=False, encoding="utf-8-sig")
    net.to_csv(OUT_NET, index=False, encoding="utf-8-sig")
    write_html(parents, net, OUT_HTML)
    logger.info("%s 行母体, %s 行网络", len(parents), len(net))
    print(OUT_HTML)
    print(OUT_K)
    print(OUT_NET)
    print("parents", len(parents), "net", len(net),
          "k_OH>k_O3", bool((net["k_OH"] > net["k_O3"]).all()))


if __name__ == "__main__":
    main()
