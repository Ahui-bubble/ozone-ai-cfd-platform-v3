# -*- coding: utf-8 -*-
"""
模块3: 用模块1 的 48 组 HRT/N 与模块2 的 k1/k2,
对煤化工+医疗每种污染物求 COD 去除率。
"""

import html
import sys
from pathlib import Path

import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import DATABASE_DIR, PROJECT_ROOT, ensure_dir, get_logger
from module3_ml.crn_ode_solver import plug_flow_reference, solve_n_cstr

logger = get_logger("crn_removal")

CFD_CSV = DATABASE_DIR / "cfd_module3_inputs.csv"
K_CSV = DATABASE_DIR / "kinetics_filled_coal_health.csv"
OUT_CSV = DATABASE_DIR / "crn_pollutant_removal.csv"
OUT_SUM = DATABASE_DIR / "crn_pollutant_removal_summary.csv"
OUT_HTML = PROJECT_ROOT / "污染物降解效率.html"

INITIAL_COD = 800.0


def run_all(cfd: pd.DataFrame, kin: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n_cfd, n_k = len(cfd), len(kin)
    logger.info("开始 %d 污染物 × %d 工况 = %d 次 CRN", n_k, n_cfd, n_k * n_cfd)
    for _, p in kin.iterrows():
        k1 = float(p["k1"])
        k2 = float(p["k2"])
        for _, c in cfd.iterrows():
            hrt = float(c["hrt_min"])
            n = float(c["n_cstr"])
            sol = solve_n_cstr(
                hrt_min=hrt, k1=k1, k2=k2,
                initial_cod=INITIAL_COD, n_cstr=n)
            pfr = plug_flow_reference(hrt, k1, INITIAL_COD)
            rows.append({
                "industry_zh": p["industry_zh"],
                "pollutant": p["pollutant"],
                "cas": p["cas"],
                "k1": k1,
                "k2": k2,
                "k_source": p["k_source"],
                "case_id": c["case_id"],
                "hrt_min": hrt,
                "n_cstr": sol["n_cstr"],
                "n_cstr_raw": n,
                "reactor_volume": c["reactor_volume"],
                "flow_rate": c["flow_rate"],
                "initial_cod": INITIAL_COD,
                "final_cod": round(sol["final_cod"], 4),
                "cod_removal": round(sol["final_cod_removal_rate"], 6),
                "pfr_upper": round(pfr, 6),
                "c_a": round(sol["c_a"], 4),
                "c_b": round(sol["c_b"], 4),
                "c_c": round(sol["c_c"], 4),
            })
    return pd.DataFrame(rows)


def summarize(detail: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for (ind, pol), g in detail.groupby(["industry_zh", "pollutant"], sort=False):
        i_max = g["cod_removal"].idxmax()
        i_min = g["cod_removal"].idxmin()
        best = g.loc[i_max]
        worst = g.loc[i_min]
        recs.append({
            "industry_zh": ind,
            "pollutant": pol,
            "cas": best["cas"],
            "k1": best["k1"],
            "k2": best["k2"],
            "k_source": best["k_source"],
            "removal_min": g["cod_removal"].min(),
            "removal_mean": g["cod_removal"].mean(),
            "removal_max": g["cod_removal"].max(),
            "best_case": best["case_id"],
            "best_hrt_min": best["hrt_min"],
            "best_n_cstr": best["n_cstr"],
            "worst_case": worst["case_id"],
            "worst_hrt_min": worst["hrt_min"],
        })
    return pd.DataFrame(recs)


def write_html(summary: pd.DataFrame, detail: pd.DataFrame, path: Path) -> None:
    def esc(x):
        return html.escape(str(x))

    def pct(x):
        return f"{100.0 * float(x):.1f}"

    body = []
    for _, r in summary.iterrows():
        mean = float(r["removal_mean"])
        if mean >= 0.80:
            cls = "hi"
        elif mean >= 0.50:
            cls = "mid"
        else:
            cls = "lo"
        src = "文献" if r["k_source"] == "literature" else "类比"
        body.append(
            f"<tr class='{cls}'>"
            f"<td>{esc(r['industry_zh'])}</td>"
            f"<td>{esc(r['pollutant'])}</td>"
            f"<td>{esc(r['cas'])}</td>"
            f"<td>{r['k1']:.4g}</td><td>{r['k2']:.4g}</td>"
            f"<td>{src}</td>"
            f"<td>{pct(r['removal_min'])}</td>"
            f"<td><b>{pct(r['removal_mean'])}</b></td>"
            f"<td>{pct(r['removal_max'])}</td>"
            f"<td>{esc(r['best_case'])}</td>"
            f"<td>{r['best_hrt_min']:.1f}</td>"
            f"<td>{r['best_n_cstr']:.0f}</td>"
            f"<td>{esc(r['worst_case'])}</td>"
            f"<td>{r['worst_hrt_min']:.1f}</td>"
            "</tr>"
        )

    n_p = len(summary)
    n_c = int(detail["case_id"].nunique())
    n_all = len(detail)
    r_all_mean = 100.0 * detail["cod_removal"].mean()
    r_all_min = 100.0 * detail["cod_removal"].min()
    r_all_max = 100.0 * detail["cod_removal"].max()
    n_hi = int((summary["removal_mean"] >= 0.80).sum())
    n_lo = int((summary["removal_mean"] < 0.50).sum())

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>污染物降解效率</title>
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
tr.hi {{ background: #eef8f0; }}
tr.mid {{ background: #fff; }}
tr.lo {{ background: #fff4e5; }}
.warn {{ background: #fff4e5; border-left: 4px solid #e8912d; padding: 10px 14px;
  margin: 12px 0; font-size: 0.9rem; }}
code {{ background: #eef2f7; padding: 1px 5px; }}
</style>
</head>
<body>
<h1>模块3 · 煤化工 / 医疗 污染物 COD 去除率</h1>
<p class="meta">
模块1: <code>cfd_module3_inputs.csv</code>（48 组 HRT/N）<br/>
模块2: <code>kinetics_filled_coal_health.csv</code>（50 种 k1/k2）<br/>
明细: <code>data/database/crn_pollutant_removal.csv</code>
</p>
<div class="card"><div class="n">{n_p}</div>污染物</div>
<div class="card"><div class="n">{n_c}</div>工况</div>
<div class="card"><div class="n">{n_all}</div>CRN 求解</div>
<div class="card"><div class="n">{r_all_min:.1f}–{r_all_max:.1f}%</div>全体去除率</div>
<div class="card"><div class="n">{r_all_mean:.1f}%</div>全体平均</div>
<div class="card"><div class="n">{n_hi}</div>平均≥80%</div>
<div class="card"><div class="n">{n_lo}</div>平均&lt;50%</div>
<div class="warn">
<b>模型</b> A --k1→ B --k2→ C；N 个等体积 CSTR 串联；出水 COD = A + 0.6 B。<br/>
COD0 = {INITIAL_COD:.0f} mg/L（一级反应，去除率与初值无关）。<br/>
表中为每种污染物在 48 组上的最低 / 平均 / 最高 COD 去除率。绿行平均≥80%，橙行平均&lt;50%。<br/>
其余 8 行业尚无 k，未计算。
</div>
<table>
<thead>
<tr>
<th>行业</th><th>污染物</th><th>CAS</th>
<th>k1</th><th>k2</th><th>k 来源</th>
<th>最低 %</th><th>平均 %</th><th>最高 %</th>
<th>最优工况</th><th>最优 HRT</th><th>最优 N</th>
<th>最差工况</th><th>最差 HRT</th>
</tr>
</thead>
<tbody>
{''.join(body)}
</tbody>
</table>
</body>
</html>
"""
    path.write_text(doc, encoding="utf-8")


def main() -> None:
    if not CFD_CSV.exists():
        raise FileNotFoundError(CFD_CSV)
    if not K_CSV.exists():
        raise FileNotFoundError(K_CSV)
    cfd = pd.read_csv(CFD_CSV)
    kin = pd.read_csv(K_CSV)
    detail = run_all(cfd, kin)
    summary = summarize(detail)
    ensure_dir(OUT_CSV)
    detail.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    summary.to_csv(OUT_SUM, index=False, encoding="utf-8-sig")
    write_html(summary, detail, OUT_HTML)
    logger.info("写入 %s / %s / %s", OUT_CSV, OUT_SUM, OUT_HTML)
    print(OUT_HTML)
    print(OUT_CSV)
    show = summary[["industry_zh", "pollutant", "removal_min",
                    "removal_mean", "removal_max", "best_case"]].copy()
    for col in ("removal_min", "removal_mean", "removal_max"):
        show[col] = (100.0 * show[col]).round(1)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
