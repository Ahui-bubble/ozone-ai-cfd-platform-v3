# -*- coding: utf-8 -*-
"""
三类技术文献: 本地 PDF 抽关键词, OpenAlex 每类补至 100 篇, 再抽 k 倍率写入 RAG。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.llm_client import chat_json
from common.paths import (
    DATABASE_DIR, K_FACTOR_BINS_JSON, K_FACTOR_RAG_CSV, PAPER_DATA_DIR,
    RAW_LITERATURE_DIR, TECH_LITERATURE_CSV, ensure_dir, ensure_project_dirs,
    get_logger,
)
from module2_knowledge.literature_harvest import (
    OpenAlexBudgetError, _doi_slug, _openalex_get, download_oa_pdf,
    extract_pdf_text, unpaywall_pdf,
)
from module3_ml.k_enhancement import (
    DEFAULT_BINS, classify_bubble, classify_catalyst, classify_packing,
    ratio_from_removal,
)

logger = get_logger("tech_literature")

TARGET_N = 100
TECHS = ("packing", "bubble", "catalyst")

DEFAULT_QUERIES = {
    "packing": [
        'packed bed catalytic ozonation particle',
        'fixed-bed reactor catalytic ozone packing',
        'catalyst pellet packing DEM CFD ozone',
        'heterogeneous catalytic ozone decomposition activated carbon packed bed',
        'packed bed particle size catalytic ozonation kinetics',
    ],
    "bubble": [
        'microbubble nanobubble ozonation wastewater',
        'ozone micro-nano bubble mass transfer kLa',
        'nanobubble catalytic ozonation',
        'bubble size ozone wastewater treatment',
        'microbubble ozone oxidation rate constant',
    ],
    "catalyst": [
        '"catalytic ozonation" "rate constant" catalyst',
        'Mn-Ce Al2O3 catalytic ozonation kinetic',
        'single-atom catalyst ozonation Fe-N-C',
        'catalytic ozonation wastewater pseudo-first-order',
        'heterogeneous catalytic ozonation Mn oxide kinetics',
    ],
}

KEYWORD_SYS = """You extract English search queries for OpenAlex.
Return ONE JSON object: {"queries": ["...", "..."]} with 4 to 6 English queries.
Each query 5-12 words, focused on ozone/ozonation plus the technology.
No markdown."""

EXTRACT_SYS = """You extract catalytic ozonation enhancement data from a paper.
Return ONE JSON object only. If a value is not reported, use null. Do not invent numbers.
Keys:
  title (string)
  pollutant (string or null)
  catalyst_type (string or null)
  particle_d_mm (number or null)
  packing_mode (string: fixed_bed, slurry, empty, unknown)
  bubble_d_um (number or null)
  k_o3_1_per_min (number or null, ozone alone)
  k_enhanced_1_per_min (number or null)
  k_ratio (number or null, k_enhanced/k_o3 if both given)
  removal_o3_pct (number or null)
  removal_enhanced_pct (number or null)
  evidence (short verbatim sentence)
"""

LIT_COLS = [
    "tech", "source", "local_file", "doi", "openalex_id", "title", "year",
    "authors", "is_oa", "pdf_path", "abstract", "search_query",
]


def _inject_openalex_key() -> None:
    if (os.environ.get("OPENALEX_API_KEY") or "").strip():
        return
    if os.name != "nt":
        return
    try:
        import winreg
        roots = (
            (winreg.HKEY_LOCAL_MACHINE,
             r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
            (winreg.HKEY_CURRENT_USER, "Environment"),
        )
        for hive, path in roots:
            try:
                with winreg.OpenKey(hive, path) as handle:
                    val, _ = winreg.QueryValueEx(handle, "OPENALEX_API_KEY")
                val = str(val or "").strip()
                if val:
                    os.environ["OPENALEX_API_KEY"] = val
                    return
            except OSError:
                continue
    except Exception:
        return


def invert_abstract(inv: Optional[dict]) -> str:
    if not inv:
        return ""
    pos = []
    for word, idxs in inv.items():
        for i in idxs or []:
            pos.append((int(i), word))
    pos.sort()
    return " ".join(w for _, w in pos)


def extract_doi(text: str) -> str:
    m = re.search(r"10\.\d{4,9}/[^\s\"<>]+", text or "")
    if not m:
        return ""
    return m.group(0).rstrip(").,;]")


def list_local_pdfs(tech: str) -> List[Path]:
    folder = PAPER_DATA_DIR / tech
    if not folder.is_dir():
        return []
    files = [p for p in folder.iterdir()
             if p.is_file() and p.suffix.lower() == ".pdf"]
    files.sort(key=lambda p: p.name.lower())
    out, seen = [], set()
    for p in files:
        key = re.sub(r"\s*\(\d+\)", "", p.stem).lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def index_local(tech: str) -> List[Dict]:
    rows = []
    for pdf in list_local_pdfs(tech):
        text = extract_pdf_text(pdf, max_chars=8000)
        title = ""
        for line in (text or "").splitlines():
            s = line.strip()
            if len(s) >= 20:
                title = s[:240]
                break
        if not title:
            title = pdf.stem[:240]
        rows.append({
            "tech": tech,
            "source": "local",
            "local_file": pdf.name,
            "doi": extract_doi(text),
            "openalex_id": "",
            "title": title,
            "year": None,
            "authors": "",
            "is_oa": True,
            "pdf_path": str(pdf),
            "abstract": (text or "")[:1800],
            "search_query": "local_upload",
        })
    logger.info("%s 本地 PDF %d 篇", tech, len(rows))
    return rows


def llm_queries(tech: str, local_rows: List[Dict]) -> List[str]:
    titles = [r.get("title") or "" for r in local_rows][:18]
    blob = "\n".join(f"- {t}" for t in titles if t)
    user = (
        f"Technology folder: {tech}\n"
        f"(packing=catalyst particle packing; bubble=micro/nano bubbles; "
        f"catalyst=catalyst-enhanced ozonation)\n"
        f"Uploaded paper titles:\n{blob or '(none)'}"
    )
    resp = chat_json(KEYWORD_SYS, user, temperature=0.1)
    qs = []
    if resp.ok and isinstance(resp.payload.get("queries"), list):
        qs = [str(x).strip() for x in resp.payload["queries"] if str(x).strip()]
    if not qs:
        logger.warning("%s 关键词抽取失败, 用默认检索式", tech)
        qs = list(DEFAULT_QUERIES[tech])
    # 保证默认式也在, 提高召回
    for q in DEFAULT_QUERIES[tech]:
        if q not in qs:
            qs.append(q)
    return qs[:8]


def search_openalex_many(query: str, n: int, seen: set) -> List[Dict]:
    out = []
    cursor = "*"
    while len(out) < n:
        params = {
            "search": query,
            "filter": "language:en,type:article",
            "per-page": 50,
            "cursor": cursor,
            "select": (
                "id,doi,title,publication_year,authorships,locations,"
                "open_access,primary_location,best_oa_location,"
                "abstract_inverted_index"
            ),
        }
        data = _openalex_get(params)
        works = data.get("results") or []
        if not works:
            break
        for w in works:
            doi = (w.get("doi") or "").replace("https://doi.org/", "")
            oid = w.get("id") or ""
            key = doi or oid
            if not key or key in seen:
                continue
            title = w.get("title") or ""
            authors = []
            for a in (w.get("authorships") or [])[:6]:
                name = (a.get("author") or {}).get("display_name")
                if name:
                    authors.append(name)
            oa = w.get("open_access") or {}
            pdf_urls = []
            for loc in (
                w.get("best_oa_location"),
                w.get("primary_location"),
                *((w.get("locations") or [])),
            ):
                if not loc:
                    continue
                u = loc.get("pdf_url") or ""
                if u and u not in pdf_urls:
                    pdf_urls.append(u)
            seen.add(key)
            out.append({
                "openalex_id": oid,
                "doi": doi,
                "title": title,
                "year": w.get("publication_year"),
                "authors": "; ".join(authors),
                "is_oa": bool(oa.get("is_oa")),
                "pdf_urls": pdf_urls,
                "abstract": invert_abstract(w.get("abstract_inverted_index")),
            })
            if len(out) >= n:
                break
        cursor = (data.get("meta") or {}).get("next_cursor")
        if not cursor:
            break
        time.sleep(0.8)
    return out


def fill_openalex(tech: str, local_rows: List[Dict], queries: List[str],
                  target: int, download_pdf: bool) -> List[Dict]:
    rows = list(local_rows)
    seen = set()
    for r in rows:
        if r.get("doi"):
            seen.add(r["doi"])
        if r.get("openalex_id"):
            seen.add(r["openalex_id"])
    dest_dir = RAW_LITERATURE_DIR / f"tech_{tech}"
    ensure_dir(dest_dir)
    for q in queries:
        need = target - len(rows)
        if need <= 0:
            break
        logger.info("%s OpenAlex: %s (还需 %d)", tech, q, need)
        try:
            hits = search_openalex_many(q, max(need, 20), seen)
        except OpenAlexBudgetError:
            raise
        except Exception as e:
            logger.error("OpenAlex 失败: %s", e)
            hits = []
        time.sleep(1.0)
        for hit in hits:
            if len(rows) >= target:
                break
            pdf_path = ""
            if download_pdf:
                dest = dest_dir / f"{_doi_slug(hit.get('doi') or '')}.pdf"
                urls = list(hit.get("pdf_urls") or [])
                extra = unpaywall_pdf(hit.get("doi") or "")
                if extra and extra not in urls:
                    urls.append(extra)
                for url in urls:
                    if download_oa_pdf(url, dest):
                        pdf_path = str(dest)
                        break
            rows.append({
                "tech": tech,
                "source": "openalex",
                "local_file": "",
                "doi": hit.get("doi") or "",
                "openalex_id": hit.get("openalex_id") or "",
                "title": hit.get("title") or "",
                "year": hit.get("year"),
                "authors": hit.get("authors") or "",
                "is_oa": bool(hit.get("is_oa") or pdf_path),
                "pdf_path": pdf_path,
                "abstract": (hit.get("abstract") or "")[:2000],
                "search_query": q,
            })
        logger.info("%s 当前 %d / %d", tech, len(rows), target)
    return rows[:target]


def rag_from_index(rows: List[Dict]) -> List[Dict]:
    """无 LLM 时先用题录建 RAG, 保证报告可检索。"""
    out = []
    for row in rows:
        blob = " ".join([
            str(row.get("title") or ""),
            str(row.get("abstract") or "")[:1500],
        ])
        rag = (
            f"{row.get('tech')}: {row.get('title') or ''}. "
            f"{(row.get('abstract') or '')[:280]}"
        )
        out.append({
            "tech": row.get("tech"),
            "title": row.get("title"),
            "doi": row.get("doi") or "",
            "year": row.get("year"),
            "source": row.get("source"),
            "catalyst_type": None,
            "catalyst_bin": classify_catalyst(blob),
            "particle_d_mm": None,
            "packing_bin": classify_packing(None, blob),
            "bubble_d_um": None,
            "bubble_bin": classify_bubble(None, blob),
            "pollutant": None,
            "k_o3": None,
            "k_enhanced": None,
            "k_ratio": None,
            "evidence": (row.get("abstract") or "")[:400],
            "rag_text": rag[:800],
        })
    return out


def extract_one(row: Dict) -> Dict:
    text = ""
    pdf = row.get("pdf_path") or ""
    if pdf and Path(pdf).is_file():
        text = extract_pdf_text(Path(pdf), max_chars=12000)
    body = text or (row.get("abstract") or "")
    user = (
        f"Tech={row.get('tech')}\nTitle={row.get('title')}\n"
        f"DOI={row.get('doi')}\n\nPaper text:\n{body[:9000] or '(title only)'}"
    )
    payload = {}
    resp = chat_json(EXTRACT_SYS, user, temperature=0.05)
    if resp.ok:
        payload = dict(resp.payload)
    else:
        logger.warning("抽 k 失败 %s: %s", (row.get("title") or "")[:60], resp.error)
    cat_txt = " ".join([
        str(payload.get("catalyst_type") or ""),
        str(row.get("title") or ""),
        body[:1500],
    ])
    pack_txt = str(payload.get("packing_mode") or "") + " " + cat_txt
    bub_txt = cat_txt
    k_o3 = _num(payload.get("k_o3_1_per_min"))
    k_en = _num(payload.get("k_enhanced_1_per_min"))
    k_ratio = _num(payload.get("k_ratio"))
    if k_ratio is None and k_o3 and k_en and k_o3 > 0:
        k_ratio = k_en / k_o3
    if k_ratio is None:
        k_ratio = ratio_from_removal(
            _num(payload.get("removal_o3_pct")),
            _num(payload.get("removal_enhanced_pct")),
        )
    if k_ratio is not None:
        k_ratio = max(0.2, min(8.0, float(k_ratio)))
    catalyst_bin = classify_catalyst(cat_txt)
    packing_bin = classify_packing(_num(payload.get("particle_d_mm")), pack_txt)
    bubble_bin = classify_bubble(_num(payload.get("bubble_d_um")), bub_txt)
    evidence = (payload.get("evidence") or "")[:400]
    rag = (
        f"{row.get('tech')}: {row.get('title') or ''}. "
        f"催化剂档={catalyst_bin}, 堆积档={packing_bin}, 气泡档={bubble_bin}. "
        f"{'k比=' + f'{k_ratio:.2f}' if k_ratio else '未给出k比'}. {evidence}"
    )
    return {
        "tech": row.get("tech"),
        "title": payload.get("title") or row.get("title"),
        "doi": row.get("doi") or "",
        "year": row.get("year"),
        "source": row.get("source"),
        "catalyst_type": payload.get("catalyst_type"),
        "catalyst_bin": catalyst_bin,
        "particle_d_mm": _num(payload.get("particle_d_mm")),
        "packing_bin": packing_bin,
        "bubble_d_um": _num(payload.get("bubble_d_um")),
        "bubble_bin": bubble_bin,
        "pollutant": payload.get("pollutant"),
        "k_o3": k_o3,
        "k_enhanced": k_en,
        "k_ratio": k_ratio,
        "evidence": evidence,
        "rag_text": rag[:800],
    }


def _num(v):
    if v is None or v == "":
        return None
    if isinstance(v, str) and v.strip().lower() in ("null", "none", "n/a", "-"):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def median_or_none(vals: List[float]) -> Optional[float]:
    vals = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    if len(vals) < 2:
        return None
    return float(statistics.median(vals))


def write_bins(rag_rows: List[Dict]) -> Dict:
    """用文献 k_ratio 中位值, 再除以基准档中位值, 使默认档保持 1。"""
    bins = {k: dict(v) for k, v in DEFAULT_BINS.items()}
    mapping = {
        "catalyst": "catalyst_bin",
        "packing": "packing_bin",
        "bubble": "bubble_bin",
    }
    refs = {
        "catalyst": "metal_oxide",
        "packing": "packed_2_5mm",
        "bubble": "micro",
    }
    by = {tech: {} for tech in mapping}
    for row in rag_rows:
        r = row.get("k_ratio")
        if r is None:
            continue
        try:
            r = float(r)
        except (TypeError, ValueError):
            continue
        for tech, col in mapping.items():
            bid = str(row.get(col) or "")
            if not bid:
                continue
            by[tech].setdefault(bid, []).append(r)
    for tech, col in mapping.items():
        raw = {}
        for bid, vals in by[tech].items():
            med = median_or_none(vals)
            if med:
                raw[bid] = med
        ref = refs[tech]
        ref_med = raw.get(ref) or median_or_none(
            [x for xs in by[tech].values() for x in xs]) or 1.0
        if ref_med <= 0:
            ref_med = 1.0
        for bid, med in raw.items():
            bins[tech][bid] = round(max(0.4, min(5.0, med / ref_med)), 4)
        bins[tech][ref] = 1.0
    ensure_dir(K_FACTOR_BINS_JSON)
    K_FACTOR_BINS_JSON.write_text(
        json.dumps(bins, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("写入分档倍率 %s", K_FACTOR_BINS_JSON)
    return bins


def save_lit(all_rows: List[Dict]) -> None:
    ensure_dir(TECH_LITERATURE_CSV)
    df = pd.DataFrame(all_rows, columns=LIT_COLS)
    df.to_csv(TECH_LITERATURE_CSV, index=False, encoding="utf-8-sig")
    for tech in TECHS:
        p = DATABASE_DIR / f"tech_literature_{tech}.csv"
        df[df["tech"] == tech].to_csv(p, index=False, encoding="utf-8-sig")


def run(target: int = TARGET_N, download_pdf: bool = True,
        extract: bool = True, skip_openalex: bool = False) -> None:
    ensure_project_dirs()
    _inject_openalex_key()
    all_rows: List[Dict] = []
    for tech in TECHS:
        local = index_local(tech)
        if skip_openalex:
            all_rows.extend(local)
            continue
        queries = llm_queries(tech, local)
        logger.info("%s 检索式: %s", tech, queries)
        try:
            filled = fill_openalex(tech, local, queries, target, download_pdf)
        except OpenAlexBudgetError as e:
            logger.error("%s", e)
            filled = local
        all_rows.extend(filled)
        save_lit(all_rows)
    save_lit(all_rows)
    logger.info("文献合计 %d 篇", len(all_rows))

    rag_rows = rag_from_index(all_rows)
    if rag_rows:
        ensure_dir(K_FACTOR_RAG_CSV)
        pd.DataFrame(rag_rows).to_csv(
            K_FACTOR_RAG_CSV, index=False, encoding="utf-8-sig")
        write_bins(rag_rows)

    if extract:
        todo = []
        extra_n = {t: 0 for t in TECHS}
        for r in all_rows:
            if r.get("source") == "local":
                todo.append(r)
                continue
            if extra_n.get(r.get("tech"), 0) >= 40:
                continue
            if r.get("pdf_path") or r.get("abstract"):
                todo.append(r)
                extra_n[r["tech"]] = extra_n.get(r["tech"], 0) + 1
        logger.info("开始抽 k, %d 条", len(todo))
        for i, row in enumerate(todo, 1):
            try:
                got = extract_one(row)
                key = (got.get("doi") or got.get("title") or "") + "|" + str(got.get("tech"))
                replaced = False
                for j, old in enumerate(rag_rows):
                    old_key = (old.get("doi") or old.get("title") or "") + "|" + str(old.get("tech"))
                    if old_key == key:
                        rag_rows[j] = got
                        replaced = True
                        break
                if not replaced:
                    rag_rows.append(got)
            except Exception as e:
                logger.warning("抽取异常: %s", e)
            if i % 10 == 0:
                pd.DataFrame(rag_rows).to_csv(
                    K_FACTOR_RAG_CSV, index=False, encoding="utf-8-sig")
                logger.info("抽 k 进度 %d/%d", i, len(todo))
        ensure_dir(K_FACTOR_RAG_CSV)
        pd.DataFrame(rag_rows).to_csv(
            K_FACTOR_RAG_CSV, index=False, encoding="utf-8-sig")
        write_bins(rag_rows)
    elif not rag_rows:
        write_bins([])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=TARGET_N)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--no-extract", action="store_true")
    parser.add_argument("--skip-openalex", action="store_true")
    args = parser.parse_args()
    run(target=args.target, download_pdf=not args.no_download,
        extract=not args.no_extract, skip_openalex=args.skip_openalex)


if __name__ == "__main__":
    main()
