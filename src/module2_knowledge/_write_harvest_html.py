# -*- coding: utf-8 -*-
"""把煤化工/医疗文献 CSV 写成简要 HTML。"""
import html
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "database" / "kinetics_from_literature_coal_health.csv"
OUT = ROOT / "煤化工与医疗文献检索结果.html"


def yn(v):
    if pd.isna(v):
        return False
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes")
    return bool(v)


def esc(x):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "-"
    return html.escape(str(x))


def fmtk(x):
    if pd.isna(x):
        return "-"
    return f"{float(x):.4g}"


def main():
    df = pd.read_csv(SRC)
    df["pdf"] = df["pdf_available"].map(yn)
    n = len(df)
    n_pdf = int(df["pdf"].sum())
    n_k = int(df["k_app_1_per_min"].notna().sum())
    n_cat = int(df["catalyst_type"].notna().sum())

    ind_html = []
    for ind, g in df.groupby("industry"):
        ind_html.append(
            f'<div class="card"><div class="n">{len(g)}</div>'
            f'<div class="l">{esc(ind)} / OA {int(g["pdf"].sum())} / k '
            f'{int(g["k_app_1_per_min"].notna().sum())}</div></div>'
        )

    k_rows = []
    for _, r in df[df["k_app_1_per_min"].notna()].iterrows():
        doi = r["doi"] if pd.notna(r["doi"]) else ""
        doi_cell = (
            f'<a href="https://doi.org/{html.escape(str(doi))}" target="_blank">'
            f"{esc(doi)}</a>" if doi else "-"
        )
        k_rows.append(
            "<tr>"
            f"<td>{esc(r['industry'])}</td><td>{esc(r['pollutant'])}</td>"
            f"<td>{esc(r['catalyst_type'])}</td><td>{esc(r['catalyst_dosage'])}</td>"
            f"<td>{fmtk(r['k_app_1_per_min'])}</td><td>{esc(r['ph'])}</td>"
            f"<td>{doi_cell}</td></tr>"
        )

    poll_rows = []
    for (ind, pol), g in df.groupby(["industry", "pollutant"]):
        poll_rows.append(
            f"<tr><td>{esc(ind)}</td><td>{esc(pol)}</td><td>{len(g)}</td>"
            f"<td>{int(g['pdf'].sum())}</td>"
            f"<td>{int(g['k_app_1_per_min'].notna().sum())}</td></tr>"
        )

    body_rows = []
    for _, r in df.iterrows():
        cls = "oa" if r["pdf"] else "bib"
        doi = r["doi"] if pd.notna(r["doi"]) else ""
        doi_cell = (
            f'<a href="https://doi.org/{html.escape(str(doi))}" target="_blank">'
            f"{esc(doi)}</a>" if doi else "-"
        )
        year = int(r["year"]) if pd.notna(r["year"]) else "-"
        flag = "OA PDF" if r["pdf"] else "仅题录"
        body_rows.append(
            f"<tr class='{cls}'><td>{esc(r['industry'])}</td>"
            f"<td>{esc(r['pollutant'])}</td>"
            f"<td class='left'>{esc(r['title'])}</td><td>{year}</td>"
            f"<td>{doi_cell}</td><td>{flag}</td>"
            f"<td>{fmtk(r['k_app_1_per_min'])}</td></tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>煤化工与医疗文献检索结果</title>
<style>
body {{ font-family: "Segoe UI","Microsoft YaHei",sans-serif; margin: 24px;
  color: #1a1a1a; background: #f7f8fa; }}
h1 {{ font-size: 1.4rem; margin-bottom: 0.2rem; }}
h2 {{ font-size: 1.1rem; margin-top: 1.6rem; border-bottom: 1px solid #ddd;
  padding-bottom: 4px; }}
.meta {{ color: #555; margin-bottom: 1rem; }}
.cards {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 1rem 0; }}
.card {{ background: #fff; border: 1px solid #e2e5ea; border-radius: 8px;
  padding: 12px 16px; min-width: 140px; }}
.card .n {{ font-size: 1.5rem; font-weight: 700; }}
.card .l {{ font-size: 0.82rem; color: #666; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 0.82rem; }}
th, td {{ border: 1px solid #e2e5ea; padding: 5px 7px; text-align: center; }}
th {{ background: #eef2f7; position: sticky; top: 0; }}
td.left {{ text-align: left; max-width: 420px; }}
tr.bib {{ background: #fafafa; color: #555; }}
tr.oa {{ background: #f3faf4; }}
.note {{ color: #444; font-size: 0.9rem; line-height: 1.6; }}
.warn {{ background: #fff4e5; border-left: 4px solid #e8912d;
  padding: 8px 12px; margin: 12px 0; font-size: 0.9rem; }}
.wrap {{ max-height: 560px; overflow: auto; border: 1px solid #e2e5ea; }}
a {{ color: #1a5fa8; }}
</style>
</head>
<body>
<h1>煤化工 / 医疗 文献检索简报</h1>
<p class="meta">数据: kinetics_from_literature_coal_health.csv &nbsp;|&nbsp;
英文 OpenAlex + 开放获取 PDF &nbsp;|&nbsp; 目标 200 篇，实得 {n} 篇</p>
<div class="cards">
  <div class="card"><div class="n">{n}</div><div class="l">题录总数</div></div>
  <div class="card"><div class="n">{n_pdf}</div><div class="l">下到 OA PDF</div></div>
  <div class="card"><div class="n">{n_k}</div><div class="l">抽出 k_app</div></div>
  <div class="card"><div class="n">{n_cat}</div><div class="l">有催化剂字段</div></div>
  {''.join(ind_html)}
</div>
<div class="warn">医疗行业 clotrimazole 只命中 3 篇，故合计 199 而非 200。
无开放 PDF 的条目只保留题录，未送千问。有 k 的条目需核对是否确为催化臭氧氧化。</div>
<h2>抽出速率常数的条目</h2>
<table>
<thead><tr><th>行业</th><th>污染物</th><th>催化剂</th><th>催化剂量</th>
<th>k_app (1/min)</th><th>pH</th><th>DOI</th></tr></thead>
<tbody>
{''.join(k_rows) if k_rows else '<tr><td colspan="7">无</td></tr>'}
</tbody>
</table>
<h2>各污染物篇数</h2>
<p class="note">设计为每种 4 篇。OA 为下到全文的数量，k 为抽出表观速率常数的数量。</p>
<div class="wrap">
<table>
<thead><tr><th>行业</th><th>污染物</th><th>篇数</th><th>OA PDF</th><th>有 k</th></tr></thead>
<tbody>{''.join(poll_rows)}</tbody>
</table>
</div>
<h2>全部题录</h2>
<div class="wrap">
<table>
<thead><tr><th>行业</th><th>污染物</th><th>标题</th><th>年</th><th>DOI</th>
<th>全文</th><th>k_app</th></tr></thead>
<tbody>{''.join(body_rows)}</tbody>
</table>
</div>
</body>
</html>
"""
    OUT.write_text(doc, encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
