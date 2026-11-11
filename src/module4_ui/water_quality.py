# -*- coding: utf-8 -*-
"""模块4 水质输入: 模块2 名单的中文名、ThOD、COD 补全。"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from module2_knowledge.pollutant_catalog import INDUSTRIES, POLLUTANTS

_UI_ORDER = (
    "coal_chemical",
    "healthcare_hospital",
    "electroplating_metal_finishing",
    "chemical_pharmaceutical",
    "textile_dyeing",
    "pulp_paper",
    "tannery",
    "food_processing",
    "metallurgy_steel",
    "electronics_semiconductor",
)
UI_INDUSTRIES: Dict[str, str] = {
    INDUSTRIES[iid]["zh"]: iid for iid in _UI_ORDER
}

# 模块2 英文名 -> 界面中文名
POLLUTANT_ZH: Dict[str, str] = {
    "phenol": "苯酚",
    "cresol": "甲酚",
    "catechol": "邻苯二酚",
    "resorcinol": "间苯二酚",
    "hydroquinone": "对苯二酚",
    "pyridine": "吡啶",
    "quinoline": "喹啉",
    "isoquinoline": "异喹啉",
    "indole": "吲哚",
    "aniline": "苯胺",
    "naphthalene": "萘",
    "2-naphthol": "2-萘酚",
    "thiophene": "噻吩",
    "cyanide": "氰化物",
    "thiocyanate": "硫氰酸盐",
    "ammonia": "氨",
    "benzene": "苯",
    "toluene": "甲苯",
    "xylene": "二甲苯",
    "fluorene": "芴",
    "phenanthrene": "菲",
    "anthracene": "蒽",
    "carbazole": "咔唑",
    "dibenzothiophene": "二苯并噻吩",
    "2,4-dimethylphenol": "2,4-二甲基苯酚",
    "ibuprofen": "布洛芬",
    "diclofenac": "双氯芬酸",
    "paracetamol": "对乙酰氨基酚",
    "carbamazepine": "卡马西平",
    "sulfamethoxazole": "磺胺甲恶唑",
    "trimethoprim": "甲氧苄啶",
    "ciprofloxacin": "环丙沙星",
    "ofloxacin": "氧氟沙星",
    "norfloxacin": "诺氟沙星",
    "amoxicillin": "阿莫西林",
    "ampicillin": "氨苄西林",
    "erythromycin": "红霉素",
    "tetracycline": "四环素",
    "doxycycline": "多西环素",
    "metronidazole": "甲硝唑",
    "caffeine": "咖啡因",
    "iopromide": "碘普罗胺",
    "iohexol": "碘海醇",
    "17-alpha-ethinylestradiol": "炔雌醇",
    "estradiol": "雌二醇",
    "propranolol": "普萘洛尔",
    "atenolol": "阿替洛尔",
    "gemfibrozil": "吉非罗齐",
    "bezafibrate": "苯扎贝特",
    "clotrimazole": "克霉唑",
    "free cyanide": "游离氰",
    "EDTA": "EDTA",
    "thiourea": "硫脲",
    "saccharin": "糖精",
    "2-butyne-1,4-diol": "2-丁炔-1,4-二醇",
    "coumarin": "香豆素",
    "formaldehyde": "甲醛",
    "benzotriazole": "苯并三氮唑",
    "2-mercaptobenzothiazole": "2-巯基苯并噻唑",
    "sodium dodecyl sulfate": "十二烷基硫酸钠",
    "citric acid": "柠檬酸",
    "tartaric acid": "酒石酸",
    "polyethylene glycol": "聚乙二醇",
    "4-nonylphenol": "4-壬基酚",
    "bisphenol A": "双酚A",
    "8-hydroxyquinoline": "8-羟基喹啉",
    "dimethylamine": "二甲胺",
    "hypophosphite": "次磷酸盐",
    "nickel-EDTA complex": "镍-EDTA配合物",
    "copper-EDTA complex": "铜-EDTA配合物",
    "hexavalent chromium": "六价铬",
    "1,4-dioxane": "1,4-二氧六环",
    "4-chlorophenol": "4-氯酚",
    "2,4-dichlorophenol": "2,4-二氯酚",
    "nitrobenzene": "硝基苯",
    "chloramphenicol": "氯霉素",
    "N,N-dimethylformamide": "N,N-二甲基甲酰胺",
    "dichloromethane": "二氯甲烷",
    "methylene blue": "亚甲基蓝",
    "methyl orange": "甲基橙",
    "rhodamine B": "罗丹明B",
    "reactive black 5": "活性黑5",
    "acid orange 7": "酸性橙7",
    "congo red": "刚果红",
    "malachite green": "孔雀石绿",
    "crystal violet": "结晶紫",
    "reactive red 120": "活性红120",
    "reactive blue 19": "活性蓝19",
    "acid red 18": "酸性红18",
    "disperse red 1": "分散红1",
    "orange II": "橙黄II",
    "indigo": "靛蓝",
    "4-nitrophenol": "4-硝基酚",
    "sodium dodecylbenzenesulfonate": "十二烷基苯磺酸钠",
    "polyvinyl alcohol": "聚乙烯醇",
    "acid yellow 17": "酸性黄17",
    "reactive orange 16": "活性橙16",
    "direct blue 15": "直接蓝15",
    "basic yellow 28": "碱性黄28",
    "lignin": "木质素",
    "vanillin": "香草醛",
    "guaiacol": "愈创木酚",
    "2-chlorophenol": "2-氯酚",
    "2,4,6-trichlorophenol": "2,4,6-三氯酚",
    "pentachlorophenol": "五氯酚",
    "chloroform": "氯仿",
    "adsorbable organic halides": "可吸附有机卤化物",
    "abietic acid": "松香酸",
    "dehydroabietic acid": "脱氢松香酸",
    "beta-sitosterol": "β-谷甾醇",
    "furfural": "糠醛",
    "hydroxymethylfurfural": "羟甲基糠醛",
    "acetic acid": "乙酸",
    "formic acid": "甲酸",
    "methanol": "甲醇",
    "anthraquinone": "蒽醌",
    "dibutyl phthalate": "邻苯二甲酸二丁酯",
    "nonylphenol": "壬基酚",
    "resin acids": "树脂酸",
    "tannic acid": "单宁酸",
    "syringaldehyde": "丁香醛",
    "sulfide": "硫化物",
    "chromium(III)": "三价铬",
    "gallic acid": "没食子酸",
    "naphthalene-2-sulfonic acid": "萘-2-磺酸",
    "4-chloro-3-methylphenol": "4-氯-3-甲基苯酚",
    "ammonium": "铵",
    "chloride": "氯离子",
    "sulfate": "硫酸根",
    "protein hydrolysate": "蛋白水解物",
    "collagen peptides": "胶原肽",
    "surfactant SDS": "SDS表面活性剂",
    "nonylphenol ethoxylate": "壬基酚聚氧乙烯醚",
    "phthalic acid": "邻苯二甲酸",
    "benzoic acid": "苯甲酸",
    "theobromine": "可可碱",
    "catechin": "儿茶素",
    "tyrosine": "酪氨酸",
    "tryptophan": "色氨酸",
    "histamine": "组胺",
    "putrescine": "腐胺",
    "cadaverine": "尸胺",
    "oleic acid": "油酸",
    "linoleic acid": "亚油酸",
    "glycerol": "甘油",
    "glucose": "葡萄糖",
    "lactose": "乳糖",
    "ethanol": "乙醇",
    "lactic acid": "乳酸",
    "geosmin": "土臭素",
    "2-methylisoborneol": "2-甲基异莰醇",
    "limonene": "柠檬烯",
    "pectin": "果胶",
    "starch": "淀粉",
    "protein": "蛋白质",
    "surfactant Tween 80": "吐温80",
    "benzo[a]pyrene": "苯并[a]芘",
    "dibenzofuran": "二苯并呋喃",
    "2-methylphenol": "2-甲基苯酚",
    "3-methylphenol": "3-甲基苯酚",
    "4-methylphenol": "4-甲基苯酚",
    "fluoranthene": "荧蒽",
    "pyrene": "芘",
    "tetramethylammonium hydroxide": "四甲基氢氧化铵",
    "isopropyl alcohol": "异丙醇",
    "acetone": "丙酮",
    "N-methyl-2-pyrrolidone": "N-甲基吡咯烷酮",
    "dimethyl sulfoxide": "二甲基亚砜",
    "ethylene glycol": "乙二醇",
    "monoethanolamine": "单乙醇胺",
    "hydrogen peroxide": "过氧化氢",
    "fluoride": "氟离子",
    "phosphate": "磷酸根",
    "copper": "铜",
    "nickel": "镍",
    "propylene glycol methyl ether": "丙二醇甲醚",
    "photoresist residues": "光刻胶残渣",
    "surfactant PFOS": "PFOS",
    "PFOA": "PFOA",
    "nitrate": "硝酸根",
}

FORMULAS: Dict[str, str] = {
    "phenol": "C6H6O",
    "cresol": "C7H8O",
    "catechol": "C6H6O2",
    "resorcinol": "C6H6O2",
    "hydroquinone": "C6H6O2",
    "pyridine": "C5H5N",
    "quinoline": "C9H7N",
    "isoquinoline": "C9H7N",
    "indole": "C8H7N",
    "aniline": "C6H7N",
    "naphthalene": "C10H8",
    "2-naphthol": "C10H8O",
    "thiophene": "C4H4S",
    "cyanide": "HCN",
    "thiocyanate": "HSCN",
    "ammonia": "NH3",
    "benzene": "C6H6",
    "toluene": "C7H8",
    "xylene": "C8H10",
    "fluorene": "C13H10",
    "phenanthrene": "C14H10",
    "anthracene": "C14H10",
    "carbazole": "C12H9N",
    "dibenzothiophene": "C12H8S",
    "2,4-dimethylphenol": "C8H10O",
    "ibuprofen": "C13H18O2",
    "diclofenac": "C14H11Cl2NO2",
    "paracetamol": "C8H9NO2",
    "carbamazepine": "C15H12N2O",
    "sulfamethoxazole": "C10H11N3O3S",
    "trimethoprim": "C14H18N4O3",
    "ciprofloxacin": "C17H18FN3O3",
    "ofloxacin": "C18H20FN3O4",
    "norfloxacin": "C16H18FN3O3",
    "amoxicillin": "C16H19N3O5S",
    "ampicillin": "C16H19N3O4S",
    "erythromycin": "C37H67NO13",
    "tetracycline": "C22H24N2O8",
    "doxycycline": "C22H24N2O8",
    "metronidazole": "C6H9N3O3",
    "caffeine": "C8H10N4O2",
    "iopromide": "C18H24I3N3O8",
    "iohexol": "C19H26I3N3O9",
    "17-alpha-ethinylestradiol": "C20H24O2",
    "estradiol": "C18H24O2",
    "propranolol": "C16H21NO2",
    "atenolol": "C14H22N2O3",
    "gemfibrozil": "C15H22O3",
    "bezafibrate": "C19H20ClNO4",
    "clotrimazole": "C22H17ClN2",
    "free cyanide": "HCN",
    "EDTA": "C10H16N2O8",
    "thiourea": "CH4N2S",
    "saccharin": "C7H5NO3S",
    "2-butyne-1,4-diol": "C4H6O2",
    "coumarin": "C9H6O2",
    "formaldehyde": "CH2O",
    "benzotriazole": "C6H5N3",
    "2-mercaptobenzothiazole": "C7H5NS2",
    "sodium dodecyl sulfate": "C12H26O4S",
    "citric acid": "C6H8O7",
    "tartaric acid": "C4H6O6",
    "polyethylene glycol": "C2H6O2",
    "4-nonylphenol": "C15H24O",
    "bisphenol A": "C15H16O2",
    "8-hydroxyquinoline": "C9H7NO",
    "dimethylamine": "C2H7N",
    "1,4-dioxane": "C4H8O2",
    "4-chlorophenol": "C6H5ClO",
    "2,4-dichlorophenol": "C6H4Cl2O",
    "nitrobenzene": "C6H5NO2",
    "chloramphenicol": "C11H12Cl2N2O5",
    "N,N-dimethylformamide": "C3H7NO",
    "dichloromethane": "CH2Cl2",
    "methylene blue": "C16H18ClN3S",
    "methyl orange": "C14H14N3NaO3S",
    "rhodamine B": "C28H31ClN2O3",
    "reactive black 5": "C26H21N5Na4O19S6",
    "acid orange 7": "C16H11N2NaO4S",
    "congo red": "C32H22N6Na2O6S2",
    "malachite green": "C23H25ClN2",
    "crystal violet": "C25H30ClN3",
    "reactive red 120": "C44H24Cl2N14Na6O20S6",
    "reactive blue 19": "C22H16N2Na2O11S3",
    "acid red 18": "C20H11N2Na3O10S3",
    "disperse red 1": "C16H18N4O3",
    "orange II": "C16H11N2NaO4S",
    "indigo": "C16H10N2O2",
    "4-nitrophenol": "C6H5NO3",
    "sodium dodecylbenzenesulfonate": "C18H29NaO3S",
    "polyvinyl alcohol": "C2H4O",
    "acid yellow 17": "C16H10Cl2N4Na2O7S2",
    "reactive orange 16": "C20H17N3Na2O11S3",
    "direct blue 15": "C34H24N6Na4O16S4",
    "basic yellow 28": "C21H27N3O5S",
    "lignin": "C10H12O3",
    "vanillin": "C8H8O3",
    "guaiacol": "C7H8O2",
    "2-chlorophenol": "C6H5ClO",
    "2,4,6-trichlorophenol": "C6H3Cl3O",
    "pentachlorophenol": "C6HCl5O",
    "chloroform": "CHCl3",
    "adsorbable organic halides": "C6H4Cl2",
    "abietic acid": "C20H30O2",
    "dehydroabietic acid": "C20H28O2",
    "beta-sitosterol": "C29H50O",
    "furfural": "C5H4O2",
    "hydroxymethylfurfural": "C6H6O3",
    "acetic acid": "C2H4O2",
    "formic acid": "CH2O2",
    "methanol": "CH4O",
    "anthraquinone": "C14H8O2",
    "dibutyl phthalate": "C16H22O4",
    "nonylphenol": "C15H24O",
    "resin acids": "C20H30O2",
    "tannic acid": "C76H52O46",
    "syringaldehyde": "C9H10O4",
    "gallic acid": "C7H6O5",
    "naphthalene-2-sulfonic acid": "C10H8O3S",
    "4-chloro-3-methylphenol": "C7H7ClO",
    "protein hydrolysate": "C6H13NO2",
    "collagen peptides": "C6H13NO2",
    "surfactant SDS": "C12H26O4S",
    "nonylphenol ethoxylate": "C19H32O3",
    "phthalic acid": "C8H6O4",
    "benzoic acid": "C7H6O2",
    "theobromine": "C7H8N4O2",
    "catechin": "C15H14O6",
    "tyrosine": "C9H11NO3",
    "tryptophan": "C11H12N2O2",
    "histamine": "C5H9N3",
    "putrescine": "C4H12N2",
    "cadaverine": "C5H14N2",
    "oleic acid": "C18H34O2",
    "linoleic acid": "C18H32O2",
    "glycerol": "C3H8O3",
    "glucose": "C6H12O6",
    "lactose": "C12H22O11",
    "ethanol": "C2H6O",
    "lactic acid": "C3H6O3",
    "geosmin": "C12H22O",
    "2-methylisoborneol": "C11H20O",
    "limonene": "C10H16",
    "pectin": "C6H10O7",
    "starch": "C6H10O5",
    "protein": "C6H13NO2",
    "surfactant Tween 80": "C64H124O26",
    "benzo[a]pyrene": "C20H12",
    "dibenzofuran": "C12H8O",
    "2-methylphenol": "C7H8O",
    "3-methylphenol": "C7H8O",
    "4-methylphenol": "C7H8O",
    "fluoranthene": "C16H10",
    "pyrene": "C16H10",
    "tetramethylammonium hydroxide": "C4H13NO",
    "isopropyl alcohol": "C3H8O",
    "acetone": "C3H6O",
    "N-methyl-2-pyrrolidone": "C5H9NO",
    "dimethyl sulfoxide": "C2H6OS",
    "ethylene glycol": "C2H6O2",
    "monoethanolamine": "C2H7NO",
    "propylene glycol methyl ether": "C4H10O2",
    "photoresist residues": "C15H16O2",
    "surfactant PFOS": "C8HF17O3S",
    "PFOA": "C8HF15O2",
    "nickel-EDTA complex": "C10H16N2O8",
    "copper-EDTA complex": "C10H16N2O8",
}

ATOMIC = {
    "C": 12.011, "H": 1.008, "O": 15.999, "N": 14.007, "S": 32.06,
    "Cl": 35.45, "F": 18.998, "Br": 79.904, "I": 126.90, "P": 30.974,
    "Na": 22.990,
}

TYPICAL_SHARES = (0.30, 0.22, 0.18, 0.16, 0.14)
SOURCE_LABEL = {
    "user": "用户填写",
    "typical_top5": "典型补全",
    "associated": "伴生补全",
}


def parse_formula(formula: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        counts[el] = counts.get(el, 0) + (int(n) if n else 1)
    return counts


def thod_from_formula(formula: str) -> float:
    """N 按生成 NH3 计; 卤素生成 HX; S 按生成硫酸计。氨的 COD 为 0。"""
    c = parse_formula(formula)
    a = c.get("C", 0)
    b = c.get("H", 0)
    o = c.get("O", 0)
    n = c.get("N", 0)
    s = c.get("S", 0)
    x = c.get("Cl", 0) + c.get("F", 0) + c.get("Br", 0) + c.get("I", 0)
    n_o2 = a + (b - x) / 4.0 - o / 2.0 - 3.0 * n / 4.0 + 2.0 * s
    mw = sum(ATOMIC[k] * v for k, v in c.items() if k in ATOMIC)
    if mw <= 0 or n_o2 <= 1e-12:
        return 0.0
    return round(32.0 * n_o2 / mw, 4)


def industry_catalog(industry_zh: str) -> List[Dict]:
    industry_id = UI_INDUSTRIES[industry_zh]
    rows = []
    for rank, (en, cas) in enumerate(POLLUTANTS[industry_id], 1):
        zh = POLLUTANT_ZH.get(en, en)
        formula = FORMULAS.get(en, "")
        rows.append({
            "rank": rank,
            "en": en,
            "name": zh,
            "cas": cas,
            "formula": formula or "-",
            "thod": thod_from_formula(formula) if formula else 0.0,
        })
    return rows


def names_for(industry_zh: str) -> List[str]:
    names = [r["name"] for r in industry_catalog(industry_zh)]
    seen = set(names)
    try:
        from module2_knowledge.k_inverse_search import load_kinetics
        df = load_kinetics()
        iid = UI_INDUSTRIES[industry_zh]
        if "industry_id" in df.columns and "pollutant" in df.columns:
            extra = df[df["industry_id"].astype(str) == str(iid)]["pollutant"]
            for en in extra.astype(str):
                zh = POLLUTANT_ZH.get(en, en)
                if zh and zh not in seen:
                    names.append(zh)
                    seen.add(zh)
    except Exception:
        pass
    return names


def _by_name(catalog: List[Dict]) -> Dict[str, Dict]:
    return {r["name"]: r for r in catalog}


def _alloc(items: List[Dict], cod: float, source: str) -> List[Dict]:
    usable = [x for x in items if x["thod"] > 1e-6]
    if not usable or cod <= 0:
        return []
    shares = list(TYPICAL_SHARES[:len(usable)])
    if len(usable) > len(shares):
        extra = 0.10 / max(len(usable) - len(shares), 1)
        shares.extend([extra] * (len(usable) - len(shares)))
    total = sum(shares) or 1.0
    out = []
    for item, w in zip(usable, shares):
        conc = (cod * (w / total)) / item["thod"]
        out.append({
            "name": item["name"],
            "en": item["en"],
            "cas": item["cas"],
            "concentration": round(conc, 3),
            "thod": item["thod"],
            "source": source,
        })
    return out


def resolve_pollutants(
    industry_zh: str,
    target_cod: float,
    user_rows: List[Dict],
) -> Tuple[List[Dict], str, str]:
    """
    返回 (污染物列表, 模式, 说明)。
    模式: typical_top5 / associated / user / overflow
    """
    catalog = industry_catalog(industry_zh)
    lookup = _by_name(catalog)
    filled = []
    for row in user_rows:
        conc = float(row.get("concentration") or 0.0)
        if conc <= 0:
            continue
        meta = lookup.get(row["name"])
        if not meta:
            continue
        filled.append({
            "name": meta["name"],
            "en": meta["en"],
            "cas": meta["cas"],
            "concentration": conc,
            "thod": meta["thod"],
            "source": "user",
        })

    if target_cod <= 0 and not filled:
        top = [r for r in catalog if r["thod"] > 1e-6][:5]
        out = _alloc(top, 500.0, "typical_top5")
        return out, "typical_top5", "COD 未测, 已按该行业最典型 5 种污染物进行设计。"

    user_cod = sum(p["concentration"] * p["thod"] for p in filled)

    if not filled:
        top = [r for r in catalog if r["thod"] > 1e-6][:5]
        out = _alloc(top, target_cod, "typical_top5")
        return out, "typical_top5", "未填明细, 已按该行业最典型 5 种污染物分摊 COD。"

    if user_cod + 0.05 >= target_cod:
        note = "明细 COD 已覆盖填写值, 按用户明细计算。"
        if user_cod > target_cod + 0.5:
            note = (f"明细折算 COD {user_cod:.1f} mg/L 已超过填写值 "
                    f"{target_cod:.1f} mg/L, 以明细为准。")
            return filled, "overflow", note
        return filled, "user", note

    used = {p["name"] for p in filled}
    companions = [r for r in catalog if r["name"] not in used and r["thod"] > 1e-6]
    take = companions[:5]
    if not take:
        return filled, "shortfall", "名单内已无伴生物可补, 明细 COD 仍低于填写值。"

    gap = target_cod - user_cod
    extra = _alloc(take, gap, "associated")
    return filled + extra, "associated", (
        f"明细折算 COD {user_cod:.1f} mg/L, 差额 {gap:.1f} mg/L "
        f"已按该行业伴生污染物补全。"
    )
