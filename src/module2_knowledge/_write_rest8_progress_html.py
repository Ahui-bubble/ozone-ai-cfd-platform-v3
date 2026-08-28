# -*- coding: utf-8 -*-
"""剩余 8 行业文献检索进度 HTML。"""
import html
from datetime import datetime
from pathlib import Path

import pandas as pd

from module2_knowledge.pollutant_catalog import INDUSTRIES, POLLUTANTS

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "database" / "kinetics_from_literature_rest8.csv"
OUT = ROOT / "剩余8行业文献检索结果.html"

REST8 = [
    "electroplating_metal_finishing",
    "chemical_pharmaceutical",
    "textile_dyeing",
    "pulp_paper",
    "tannery",
    "food_processing",
    "metallurgy_steel",
    "electronics_semiconductor",
]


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
    notes = df["extraction_notes"].fillna("").astype(str)
    df["no_hit"] = notes.str.contains("no English OpenAlex hit", case=False)

    n = len(df)
    n_pdf = int(df["pdf"].sum())
    n_k = int(df["k_app_1_per_min"].notna().sum())
    n_fake = int(df["no_hit"].sum())
    n_real = n - n_fake
    target = 8 * 25 * 4

    en_to_id = {meta["en"]: iid for iid, meta in INDUSTRIES.items()}
    en_to_zh = {meta["en"]: meta["zh"] for meta in INDUSTRIES.values()}

    done_ids = set()
    for en in df["industry"].dropna().unique():
        done_ids.add(en_to_id.get(en, en))

    ind_cards = []
    status_rows = []
    for iid in REST8:
        meta = INDUSTRIES[iid]
        g = df[df["industry"] == meta["en"]]
        n_g = len(g)
        n_p = int(g["pdf"].sum()) if n_g else 0
        n_kk = int(g["k_app_1_per_min"].notna().sum()) if n_g else 0
        n_pol = g["pollutant"].nunique() if n_g else 0
        fake = int(g["no_hit"].sum()) if n_g else 0
        if n_g == 0:
            st = "未开始"
            cls = "todo"
        elif n_pol >= 25:
            st = "已完成 25 种"
            cls = "ok"
        else:
            st = f"部分完成 {n_pol}/25 种"
            cls = "mid"
        ind_cards.append(
            f'<div class="card {cls}"><div class="n">{n_g}</div>'
            f'<div class="l">{esc(meta["zh"])}<br/>{st}<br/>'
            f'OA {n_p} / k {n_kk} / 假空 {fake}</div></div>'
        )
        status_rows.append(
            f"<tr class='{cls}'><td>{esc(meta['zh'])}</td>"
            f"<td>{esc(meta['en'])}</td><td>{n_pol}/25</td>"
            f"<td>{n_g}</td><td>{n_p}</td><td>{n_kk}</td>"
            f"<td>{fake}</td><td>{esc(st)}</td></tr>"
        )

    poll_rows = []
    for iid in REST8:
        meta = INDUSTRIES[iid]
        g_all = df[df["industry"] == meta["en"]]
        catalog = POLLUTANTS[iid]
        for en, _cas in catalog:
            g = g_all[g_all["pollutant"] == en]
            if len(g) == 0:
                poll_rows.append(
                    f"<tr class='todo'><td>{esc(meta['zh'])}</td>"
                    f"<td>{esc(en)}</td><td>0</td><td>0</td><td>0</td>"
                    f"<td>未检索</td></tr>"
                )
                continue
            fake = bool(g["no_hit"].any()) and int(g["pdf"].sum()) == 0 and g["doi"].isna().all()
            flag = "无命中空行" if fake else ("有 OA" if int(g["pdf"].sum()) else "仅题录")
            cls = "bad" if fake else ("oa" if int(g["pdf"].sum()) else "bib")
            poll_rows.append(
                f"<tr class='{cls}'><td>{esc(meta['zh'])}</td>"
                f"<td>{esc(en)}</td><td>{len(g)}</td>"
                f"<td>{int(g['pdf'].sum())}</td>"
                f"<td>{int(g['k_app_1_per_min'].notna().sum())}</td>"
                f"<td>{flag}</td></tr>"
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
            f"<td>{esc(en_to_zh.get(r['industry'], r['industry']))}</td>"
            f"<td>{esc(r['pollutant'])}</td>"
            f"<td>{esc(r['catalyst_type'])}</td>"
            f"<td>{fmtk(r['k_app_1_per_min'])}</td>"
            f"<td>{doi_cell}</td>"
            f"<td class='left'>{esc(r['extraction_notes'])}</td></tr>"
        )

    body_rows = []
    for _, r in df.iterrows():
        cls = "bad" if r["no_hit"] else ("oa" if r["pdf"] else "bib")
        doi = r["doi"] if pd.notna(r["doi"]) else ""
        doi_cell = (
            f'<a href="https://doi.org/{html.escape(str(doi))}" target="_blank">'
            f"{esc(doi)}</a>" if doi else "-"
        )
        year = int(r["year"]) if pd.notna(r["year"]) else "-"
        flag = "无命中" if r["no_hit"] else ("OA PDF" if r["pdf"] else "仅题录")
        body_rows.append(
            f"<tr class='{cls}'><td>{esc(en_to_zh.get(r['industry'], r['industry']))}</td>"
            f"<td>{esc(r['pollutant'])}</td>"
            f"<td class='left'>{esc(r['title'])}</td><td>{year}</td>"
            f"<td>{doi_cell}</td><td>{flag}</td>"
            f"<td>{fmtk(r['k_app_1_per_min'])}</td></tr>"
        )

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>剩余8行业文献检索结果</title>
<style>
body {{ font-family: "Segoe UI","Microsoft YaHei",sans-serif; margin: 24px;
  color: #1a1a1a; background: #f7f8fa; }}
h1 {{ font-size: 1.35rem; }}
h2 {{ font-size: 1.05rem; margin-top: 1.5rem; border-bottom: 1px solid #ddd;
  padding-bottom: 4px; }}
.meta, .note {{ color: #444; font-size: 0.92rem; line-height: 1.65; }}
.card {{ display: inline-block; background: #fff; border: 1px solid #e2e5ea;
  border-radius: 8px; padding: 12px 16px; margin: 6px 8px 6px 0; min-width: 140px;
  vertical-align: top; }}
.card .n {{ font-size: 1.4rem; font-weight: 700; }}
.card .l {{ font-size: 0.82rem; color: #555; line-height: 1.45; }}
.card.ok {{ background: #eef8f0; }}
.card.mid {{ background: #fff8ee; }}
.card.todo {{ background: #f4f4f6; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 0.84rem; }}
th, td {{ border: 1px solid #e2e5ea; padding: 5px 7px; text-align: center; }}
th {{ background: #eef2f7; position: sticky; top: 0; }}
td.left {{ text-align: left; max-width: 420px; }}
tr.ok {{ background: #eef8f0; }}
tr.mid {{ background: #fff8ee; }}
tr.todo {{ background: #f4f4f6; color: #777; }}
tr.oa {{ background: #eef8f0; }}
tr.bib {{ background: #fff; }}
tr.bad {{ background: #fdecea; }}
.warn {{ background: #fff4e5; border-left: 4px solid #e8912d; padding: 10px 14px;
  margin: 12px 0; font-size: 0.9rem; }}
.wrap {{ max-height: 520px; overflow: auto; border: 1px solid #e2e5ea; }}
code {{ background: #eef2f7; padding: 1px 5px; }}
a {{ color: #1a5fa8; }}
</style>
</head>
<body>
<h1>剩余 8 行业文献检索结果</h1>
<p class="meta">生成时间 {now} &nbsp;|&nbsp;
数据 <code>kinetics_from_literature_rest8.csv</code> &nbsp;|&nbsp;
目标 {target} 条（8×25×4）&nbsp;|&nbsp; 本轮已结束</p>
<div class="card"><div class="n">{n}</div>CSV 行</div>
<div class="card"><div class="n">{n_real}</div>有效题录(扣空行)</div>
<div class="card"><div class="n">{n_pdf}</div>OA PDF</div>
<div class="card"><div class="n">{n_k}</div>抽出 k_app</div>
<div class="card"><div class="n">{n_fake}</div>无命中空行</div>
<div class="card"><div class="n">{100.0 * n / target:.1f}%</div>相对 800 行</div>
{''.join(ind_cards)}
<div class="warn">
<b>说明</b><br/>
OpenAlex 英文检索 + 仅下载开放获取 PDF。无 OA 只留题录，未送千问。<br/>
部分污染物不足 4 篇，是检索命中少，不是任务中断。<br/>
抽出的 k_app 需核对是否确为该污染物的催化臭氧氧化动力学。
</div>
<h2>分行业</h2>
<table>
<thead><tr><th>行业</th><th>英文</th><th>污染物</th><th>行数</th>
<th>OA PDF</th><th>有 k</th><th>空行</th><th>状态</th></tr></thead>
<tbody>{''.join(status_rows)}</tbody>
</table>
<h2>抽出 k_app 的条目</h2>
<p class="note">需人工核对是否确为该污染物的催化臭氧氧化 k。</p>
<table>
<thead><tr><th>行业</th><th>污染物</th><th>催化剂</th><th>k_app</th>
<th>DOI</th><th>摘录说明</th></tr></thead>
<tbody>
{''.join(k_rows) if k_rows else '<tr><td colspan="6">无</td></tr>'}
</tbody>
</table>
<h2>各污染物进度（含未检索）</h2>
<div class="wrap">
<table>
<thead><tr><th>行业</th><th>污染物</th><th>篇数</th><th>OA PDF</th>
<th>有 k</th><th>标记</th></tr></thead>
<tbody>{''.join(poll_rows)}</tbody>
</table>
</div>
<h2>已写入题录</h2>
<div class="wrap">
<table>
<thead><tr><th>行业</th><th>污染物</th><th>标题</th><th>年</th>
<th>DOI</th><th>全文</th><th>k_app</th></tr></thead>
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
