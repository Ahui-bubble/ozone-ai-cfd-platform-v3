# -*- coding: utf-8 -*-
"""
用煤化工/医疗已抽出的可靠 k 作基准, 按官能团相对活性补全同行业其余污染物。

公式:
    k_app = k_ref × f_class × f_sub
    k1    = k_app
    k2    = α × k1

k_ref 取文献中目标污染物匹配、且为催化臭氧氧化的表观一级常数。
当前可靠样本仅酚: 0.071 1/min (Fe3O4/AC, pH 7)。
α 取模块3 现有 CRN 示例比 0.03/0.08 = 0.375。
f_class / f_sub 为相对酚的臭氧/羟基自由基反应性标度, 不是新实验。
"""

import html
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import DATABASE_DIR, PROJECT_ROOT, ensure_dir, get_logger
from module2_knowledge.pollutant_catalog import pollutants_for

logger = get_logger("k_fill")

K_REF = 0.071          # 1/min, phenol catalytic ozonation
K_REF_DOI = "10.1186/2052-336x-12-50"
K_REF_POLLUTANT = "phenol"
ALPHA_K2 = 0.375       # k2/k1 from CRN demo 0.03/0.08
K1_MIN, K1_MAX = 0.01, 0.30

SRC_CSV = DATABASE_DIR / "kinetics_from_literature_coal_health.csv"
OUT_CSV = DATABASE_DIR / "kinetics_filled_coal_health.csv"
OUT_HTML = PROJECT_ROOT / "煤化工与医疗k值补全.html"

# (f_class, f_sub) 相对酚
RELATIVE: Dict[str, Tuple[float, float, str]] = {
    "phenol": (1.00, 1.00, "酚, 基准物"),
    "cresol": (1.00, 0.90, "甲基酚, 略钝化"),
    "catechol": (1.00, 1.20, "邻二酚, 更易氧化"),
    "resorcinol": (1.00, 1.15, "间二酚"),
    "hydroquinone": (1.00, 1.25, "对二酚, 最快"),
    "2,4-dimethylphenol": (1.00, 0.85, "二甲基酚, 位阻"),
    "aniline": (1.10, 1.00, "活化芳胺"),
    "pyridine": (0.40, 1.00, "缺电子氮杂环"),
    "quinoline": (0.45, 1.00, "稠环氮杂"),
    "isoquinoline": (0.42, 1.00, "稠环氮杂"),
    "indole": (0.55, 1.00, "富电子五元氮杂"),
    "carbazole": (0.32, 1.00, "大稠环氮杂, 较惰"),
    "naphthalene": (0.55, 1.00, "两环芳烃"),
    "2-naphthol": (0.70, 1.00, "萘酚, 羟基加速"),
    "fluorene": (0.40, 1.00, "三环芳烃"),
    "phenanthrene": (0.35, 1.00, "三环芳烃"),
    "anthracene": (0.38, 1.00, "三环芳烃"),
    "thiophene": (0.30, 1.00, "硫杂环"),
    "dibenzothiophene": (0.25, 1.00, "大硫杂环"),
    "cyanide": (1.20, 1.00, "臭氧直接进攻 CN"),
    "thiocyanate": (0.55, 1.00, "SCN 慢于 CN"),
    "ammonia": (0.12, 1.00, "中性 pH 臭氧很慢"),
    "benzene": (0.28, 1.00, "无取代苯"),
    "toluene": (0.32, 1.00, "甲基活化"),
    "xylene": (0.35, 1.00, "二甲基苯"),
    "ibuprofen": (0.70, 1.00, "芳基 NSAID"),
    "diclofenac": (1.10, 1.00, "活化芳环+双键"),
    "paracetamol": (0.95, 1.00, "酚酰胺, 近酚"),
    "carbamazepine": (0.80, 1.00, "烯键较活泼"),
    "sulfamethoxazole": (0.75, 1.00, "磺胺"),
    "trimethoprim": (0.60, 1.00, "嘧啶二胺"),
    "ciprofloxacin": (0.55, 1.00, "氟喹诺酮"),
    "ofloxacin": (0.52, 1.00, "氟喹诺酮"),
    "norfloxacin": (0.52, 1.00, "氟喹诺酮"),
    "amoxicillin": (0.85, 1.00, "β-内酰胺"),
    "ampicillin": (0.80, 1.00, "β-内酰胺"),
    "erythromycin": (0.35, 1.00, "大环内酯, 较惰"),
    "tetracycline": (0.90, 1.00, "多酚羟基"),
    "doxycycline": (0.88, 1.00, "四环素类"),
    "metronidazole": (0.50, 1.00, "硝基咪唑"),
    "caffeine": (0.45, 1.00, "黄嘌呤"),
    "iopromide": (0.18, 1.00, "碘造影剂, 很难矿化"),
    "iohexol": (0.18, 1.00, "碘造影剂"),
    "17-alpha-ethinylestradiol": (1.05, 1.00, "酚甾体"),
    "estradiol": (1.05, 1.00, "酚甾体"),
    "propranolol": (0.65, 1.00, "β受体阻滞剂"),
    "atenolol": (0.60, 1.00, "β受体阻滞剂"),
    "gemfibrozil": (0.50, 1.00, "苯氧酸类"),
    "bezafibrate": (0.50, 1.00, "苯氧酸类"),
    "clotrimazole": (0.40, 1.00, "咪唑抗真菌"),
}


def _clip(k: float) -> float:
    return round(min(K1_MAX, max(K1_MIN, k)), 5)


def measured_k(df: pd.DataFrame) -> Dict[str, float]:
    """只收目标物匹配、且为催化臭氧氧化的 k_app。当前仅酚这一条过关。"""
    out: Dict[str, float] = {}
    for _, r in df.iterrows():
        if str(r.get("pollutant") or "").strip() != K_REF_POLLUTANT:
            continue
        if str(r.get("doi") or "").replace("https://doi.org/", "") != K_REF_DOI:
            continue
        k = r.get("k_app_1_per_min")
        if pd.isna(k):
            continue
        notes = str(r.get("extraction_notes") or "").lower()
        if "not " in notes and "phenol" in notes and "pollutant" in notes:
            continue
        out[K_REF_POLLUTANT] = float(k)
    return out


def fill_industry(industry_id: str, measured: Dict[str, float]) -> List[Dict]:
    rows = []
    for item in pollutants_for(industry_id, 25):
        name = item["pollutant_en"]
        f_class, f_sub, reason = RELATIVE.get(name, (0.50, 1.00, "未单列, 取中等惰性 0.50"))
        k_meas = measured.get(name)
        if k_meas is not None and name == K_REF_POLLUTANT:
            k1 = _clip(k_meas)
            src = "literature"
            formula = f"k1={k1} (DOI {K_REF_DOI})"
        else:
            k1 = _clip(K_REF * f_class * f_sub)
            src = "analog_scale"
            formula = (
                f"k_app={K_REF}×{f_class}×{f_sub}={K_REF * f_class * f_sub:.5f} "
                f"(clip [{K1_MIN},{K1_MAX}])"
            )
        k2 = _clip(ALPHA_K2 * k1)
        rows.append({
            "industry_id": industry_id,
            "industry": item["industry_en"],
            "industry_zh": item["industry_zh"],
            "pollutant": name,
            "cas": item["cas"],
            "f_class": f_class,
            "f_sub": f_sub,
            "k_app_measured": k_meas if name == K_REF_POLLUTANT else None,
            "k1": k1,
            "k2": k2,
            "k_source": src,
            "formula": formula,
            "reason": reason,
            "k_ref": K_REF,
            "alpha_k2": ALPHA_K2,
        })
    return rows


def write_html(df: pd.DataFrame, path: Path) -> None:
    def esc(x):
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return "-"
        return html.escape(str(x))

    body = []
    for _, r in df.iterrows():
        cls = "meas" if r["k_source"] == "literature" else "fill"
        km = "-" if pd.isna(r["k_app_measured"]) else f"{r['k_app_measured']:.4g}"
        body.append(
            f"<tr class='{cls}'><td>{esc(r['industry_zh'])}</td>"
            f"<td>{esc(r['pollutant'])}</td><td>{esc(r['cas'])}</td>"
            f"<td>{r['f_class']:.2f}</td><td>{r['f_sub']:.2f}</td>"
            f"<td>{km}</td><td>{r['k1']:.4g}</td><td>{r['k2']:.4g}</td>"
            f"<td>{esc(r['k_source'])}</td>"
            f"<td class='left'>{esc(r['reason'])}</td></tr>"
        )
    n = len(df)
    n_m = int((df["k_source"] == "literature").sum())
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>煤化工与医疗 k 值补全</title>
<style>
body {{ font-family: "Segoe UI","Microsoft YaHei",sans-serif; margin: 24px;
  color: #1a1a1a; background: #f7f8fa; }}
h1 {{ font-size: 1.35rem; }}
.meta, .note {{ color: #444; font-size: 0.92rem; line-height: 1.65; }}
.card {{ display: inline-block; background: #fff; border: 1px solid #e2e5ea;
  border-radius: 8px; padding: 12px 16px; margin: 6px 8px 6px 0; }}
.card .n {{ font-size: 1.4rem; font-weight: 700; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 0.84rem; }}
th, td {{ border: 1px solid #e2e5ea; padding: 5px 7px; text-align: center; }}
th {{ background: #eef2f7; }}
td.left {{ text-align: left; }}
tr.meas {{ background: #eef8f0; }}
tr.fill {{ background: #fff; }}
.warn {{ background: #fff4e5; border-left: 4px solid #e8912d; padding: 10px 14px;
  margin: 12px 0; font-size: 0.9rem; }}
code {{ background: #eef2f7; padding: 1px 5px; }}
</style>
</head>
<body>
<h1>煤化工 / 医疗 污染物 k 值补全</h1>
<p class="meta">检索进程已结束。文献中可直接采用的催化臭氧氧化 k 仅酚
<code>k_ref = {K_REF} 1/min</code>(DOI {K_REF_DOI})。</p>
<div class="card"><div class="n">{n}</div>污染物行</div>
<div class="card"><div class="n">{n_m}</div>文献实测</div>
<div class="card"><div class="n">{n - n_m}</div>类比补全</div>
<div class="warn">
<b>公式</b><br/>
k_app = k_ref × f_class × f_sub<br/>
k1 = k_app &nbsp;&nbsp; k2 = {ALPHA_K2} × k1<br/>
再裁到 [{K1_MIN}, {K1_MAX}] 1/min, 与模块3 参数空间一致。<br/>
f_class 是相对酚的臭氧/羟基自由基反应性; f_sub 是同族取代基修正。
这不是新实验, 只供模块3 先跑通。碘造影剂、氨等惰性物 k 会明显低于酚。
</div>
<table>
<thead>
<tr><th>行业</th><th>污染物</th><th>CAS</th><th>f_class</th><th>f_sub</th>
<th>文献 k</th><th>k1 (1/min)</th><th>k2 (1/min)</th><th>来源</th><th>说明</th></tr>
</thead>
<tbody>
{''.join(body)}
</tbody>
</table>
</body>
</html>
"""
    path.write_text(doc, encoding="utf-8")


def main() -> Path:
    if not SRC_CSV.exists():
        raise FileNotFoundError(SRC_CSV)
    raw = pd.read_csv(SRC_CSV)
    measured = measured_k(raw)
    logger.info("采用的文献 k: %s", measured)
    rows = []
    rows.extend(fill_industry("coal_chemical", measured))
    rows.extend(fill_industry("healthcare_hospital", measured))
    df = pd.DataFrame(rows)
    ensure_dir(OUT_CSV)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    write_html(df, OUT_HTML)
    logger.info("写入 %s 与 %s", OUT_CSV, OUT_HTML)
    print(OUT_CSV)
    print(OUT_HTML)
    return OUT_CSV


if __name__ == "__main__":
    main()
