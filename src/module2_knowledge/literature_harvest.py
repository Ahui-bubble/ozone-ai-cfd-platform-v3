# -*- coding: utf-8 -*-
"""
按「行业-污染物」英文检索催化臭氧氧化文献, 只下载开放获取 PDF。
无 OA 时保留题录。千问抽动力学 JSON; 曲线图走 qwen-vl。
不使用 Sci-Hub 或任何未授权下载渠道。
"""

import argparse
import base64
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.llm_client import chat_json, chat_vision_json
from common.paths import (
    EXTRACTED_IMAGES_DIR, KINETICS_DB, LITERATURE_KINETICS_CSV,
    RAW_LITERATURE_DIR, ensure_dir, ensure_project_dirs,
    get_logger,
)
from module2_knowledge.pollutant_catalog import (
    INDUSTRIES, pollutants_for, save_catalog_csv,
)

logger = get_logger("literature_harvest")

OPENALEX = "https://api.openalex.org/works"
UA = "OzoneAI-CFD-Platform/1.0 (literature harvest; mailto:openalex@example.com)"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA})
_OPENALEX_KEY_LOGGED = False


class OpenAlexBudgetError(RuntimeError):
    """当日额度用尽, 应立刻停, 不要写成假空行。"""


def _openalex_api_key() -> str:
    k = (os.environ.get("OPENALEX_API_KEY") or "").strip()
    if k:
        return k
    if os.name != "nt":
        return ""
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
                    return val
            except OSError:
                continue
    except Exception:
        return ""
    return ""


def _openalex_headers() -> dict:
    headers = {}
    key = _openalex_api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers

EXTRACT_SYSTEM = """You are an expert on catalytic ozonation kinetics.
Read the paper text. Return ONE JSON object only. No markdown, no extra text.
If a value is not reported, use null. Never invent numbers.
JSON keys:
  industry (string)
  pollutant (string)
  cas (string or null)
  catalyst_type (string or null)
  catalyst_dosage (string or null, keep original unit, e.g. "1.0 g/L")
  catalyst_dosage_g_l (number or null, convert to g/L if possible)
  bubble_d_um (number or null, mean bubble diameter in micrometers)
  k_app_1_per_min (number or null, pseudo-first-order rate constant in 1/min)
  k1 (number or null, if a two-step scheme is given, 1/min)
  k2 (number or null, 1/min)
  ph (number or null)
  ozone_dose (string or null, keep unit)
  is_ozone_excess (boolean or null; true if ozone is continuous/excess/saturated)
  temperature_c (number or null)
  raw_kinetic_text (string: verbatim sentences about kinetics/rate constants)
  extraction_notes (string: short reason if k is missing)
"""

VISION_SYSTEM = """You read degradation-curve figures from catalytic ozonation papers.
Return ONE JSON object only. No markdown.
Keys:
  k_app_1_per_min (number or null, 1/min; only if a rate constant is printed or clearly fit)
  time_min (array of numbers or null)
  concentration (array of numbers or null, same length as time_min)
  y_is_normalized (boolean or null)
  figure_notes (string)
If the image is not a kinetic curve, all numeric fields must be null.
Do not invent points.
"""


def _slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return s[:80] or "unknown"


def _doi_slug(doi: str) -> str:
    return _slug((doi or "no_doi").replace("/", "_"))


def _connect():
    ensure_dir(KINETICS_DB)
    conn = sqlite3.connect(KINETICS_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS LiteratureMeta (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            industry_id TEXT, industry_en TEXT, pollutant_en TEXT, cas TEXT,
            doi TEXT, title TEXT, year INTEGER, authors TEXT,
            openalex_id TEXT, is_oa INTEGER, pdf_path TEXT,
            search_query TEXT, created_at TEXT,
            UNIQUE(doi, pollutant_en)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS LiteratureQwenText (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            meta_id INTEGER,
            source TEXT,
            model TEXT,
            raw_text TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    return conn


def english_query(pollutant: str, wastewater: str) -> str:
    return (
        f'"catalytic ozonation" "{pollutant}" '
        f'(kinetic OR "rate constant" OR "pseudo-first-order")'
    )


def _location_pdf(loc: Optional[dict]) -> str:
    if not loc:
        return ""
    return loc.get("pdf_url") or ""


def _collect_pdf_urls(work: dict) -> List[str]:
    urls = []
    oa = work.get("open_access") or {}
    for loc in (
        work.get("best_oa_location"),
        work.get("primary_location"),
        *((work.get("locations") or [])),
    ):
        u = _location_pdf(loc)
        if u and u not in urls:
            urls.append(u)
    oa_url = oa.get("oa_url") or ""
    if oa_url and oa_url not in urls:
        urls.append(oa_url)
    return urls


def unpaywall_pdf(doi: str) -> str:
    if not doi:
        return ""
    mail = "openalex@example.com"
    try:
        r = SESSION.get(
            f"https://api.unpaywall.org/v2/{doi}",
            params={"email": mail}, timeout=30)
        if r.status_code != 200:
            return ""
        data = r.json()
        loc = data.get("best_oa_location") or {}
        return loc.get("url_for_pdf") or ""
    except Exception:
        return ""


def _openalex_get(params: dict, retries: int = 8) -> dict:
    global _OPENALEX_KEY_LOGGED
    delay = 5.0
    last = None
    headers = _openalex_headers()
    if not _OPENALEX_KEY_LOGGED:
        if headers.get("Authorization"):
            logger.info("OpenAlex 已使用 API key")
        else:
            logger.warning("未检测到 OPENALEX_API_KEY, 走匿名额度")
        _OPENALEX_KEY_LOGGED = True
    for i in range(retries):
        try:
            r = SESSION.get(OPENALEX, params=params, headers=headers, timeout=60)
            if r.status_code == 429:
                body = r.text or ""
                if "Insufficient budget" in body:
                    raise OpenAlexBudgetError(
                        "OpenAlex 当日额度用尽, 停止检索以免写入假空行")
                logger.warning("OpenAlex HTTP 429, %.0fs 后重试 %d/%d",
                               delay, i + 1, retries)
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            if r.status_code in (500, 502, 503, 504):
                logger.warning("OpenAlex HTTP %s, %.0fs 后重试 %d/%d",
                               r.status_code, delay, i + 1, retries)
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            r.raise_for_status()
            return r.json()
        except OpenAlexBudgetError:
            raise
        except Exception as e:
            last = e
            logger.warning("OpenAlex 异常 (%s), %.0fs 后重试 %d/%d",
                           e, delay, i + 1, retries)
            time.sleep(delay)
            delay = min(delay * 2, 120)
    raise RuntimeError(f"OpenAlex 多次失败: {last}")


def _parse_works(works: List[dict], n: int, seen: Optional[set] = None,
                 skip_review: bool = True) -> List[Dict]:
    seen = seen if seen is not None else set()
    out = []
    for w in works or []:
        title = w.get("title") or ""
        if skip_review and "review" in title.lower():
            continue
        doi = (w.get("doi") or "").replace("https://doi.org/", "")
        key = doi or (w.get("id") or "")
        if key in seen:
            continue
        authors = []
        for a in (w.get("authorships") or [])[:8]:
            name = (a.get("author") or {}).get("display_name")
            if name:
                authors.append(name)
        oa = w.get("open_access") or {}
        out.append({
            "openalex_id": w.get("id") or "",
            "doi": doi,
            "title": title,
            "year": w.get("publication_year"),
            "authors": "; ".join(authors),
            "is_oa": bool(oa.get("is_oa")),
            "pdf_urls": _collect_pdf_urls(w),
        })
        seen.add(key)
        if len(out) >= n:
            break
    return out


def search_openalex(query: str, n: int = 8) -> List[Dict]:
    params = {
        "search": query,
        "filter": "language:en,type:article,open_access.is_oa:true",
        "per-page": max(n, 8),
        "select": (
            "id,doi,title,publication_year,authorships,locations,"
            "open_access,primary_location,best_oa_location"
        ),
    }
    data = _openalex_get(params)
    out = _parse_works(data.get("results") or [], n, skip_review=True)
    if len(out) < n:
        params["filter"] = "language:en,type:article"
        data = _openalex_get(params)
        seen = {x["doi"] or x["openalex_id"] for x in out}
        extra = _parse_works(data.get("results") or [], n - len(out),
                             seen=seen, skip_review=False)
        out.extend(extra)
    return out


def download_oa_pdf(url: str, dest: Path) -> bool:
    if not url:
        return False
    try:
        r = SESSION.get(url, timeout=90, allow_redirects=True)
        if r.status_code != 200:
            return False
        head = r.content[:8]
        if not head.startswith(b"%PDF"):
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(r.content)
        return True
    except Exception as e:
        logger.warning("PDF 下载失败: %s", e)
        return False


def extract_pdf_text(pdf_path: Path, max_chars: int = 14000) -> str:
    try:
        import fitz
    except ImportError:
        logger.warning("未安装 pymupdf")
        return ""
    try:
        doc = fitz.open(pdf_path)
        text = "\n".join(page.get_text("text") for page in doc)
        doc.close()
        return text[:max_chars]
    except Exception as e:
        logger.error("读 PDF 失败 %s: %s", pdf_path.name, e)
        return ""


def extract_pdf_images(pdf_path: Path, out_dir: Path, limit: int = 3) -> List[Path]:
    try:
        import fitz
    except ImportError:
        return []
    saved: List[Path] = []
    try:
        doc = fitz.open(pdf_path)
        cands = []
        for pi, page in enumerate(doc):
            for img in page.get_images(full=True):
                xref = img[0]
                pix = fitz.Pixmap(doc, xref)
                if pix.n > 4:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                if pix.width < 120 or pix.height < 80:
                    continue
                cands.append((pix.width * pix.height, pi, xref, pix))
        cands.sort(key=lambda x: x[0], reverse=True)
        stem = pdf_path.stem
        for i, (_, pi, xref, pix) in enumerate(cands[:limit]):
            p = out_dir / f"{stem}_p{pi+1}_{i}.png"
            pix.save(str(p))
            saved.append(p)
        doc.close()
    except Exception as e:
        logger.warning("抽图失败 %s: %s", pdf_path.name, e)
    return saved


def _nullish(v):
    if v is None:
        return None
    if isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a", "-"):
        return None
    return v


def _num(v):
    v = _nullish(v)
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def analyze_with_qwen(text: str, industry_en: str, pollutant: str, cas: str,
                      images: List[Path]) -> Dict:
    user = (
        f"Industry: {industry_en}\nTarget pollutant: {pollutant}\nCAS: {cas or 'unknown'}\n\n"
        f"Paper text:\n{text or '(no full text; bibliographic record only)'}"
    )
    resp = chat_json(EXTRACT_SYSTEM, user, backend="qwen", temperature=0.05)
    payload = dict(resp.payload) if resp.ok and resp.payload else {}
    raw_blocks = []
    if resp.content:
        raw_blocks.append(("text", resp.model, resp.content))
    if not resp.ok:
        logger.warning("千问正文抽取失败: %s", resp.error)

    if images:
        b64s = []
        for p in images[:3]:
            b64s.append(base64.b64encode(p.read_bytes()).decode("ascii"))
        vresp = chat_vision_json(
            VISION_SYSTEM,
            f"Pollutant={pollutant}. Extract kinetic constant or curve points.",
            b64s, backend="qwen", temperature=0.05)
        if vresp.ok and vresp.payload:
            vk = _num(vresp.payload.get("k_app_1_per_min"))
            if vk is not None and payload.get("k_app_1_per_min") in (None, "", 0):
                payload["k_app_1_per_min"] = vk
            notes = payload.get("extraction_notes") or ""
            fig_n = vresp.payload.get("figure_notes") or ""
            payload["extraction_notes"] = (notes + " | figure: " + fig_n).strip(" |")
        if vresp.content:
            raw_blocks.append(("vision", vresp.model, vresp.content))
        if not vresp.ok:
            logger.warning("千问读图失败: %s", vresp.error)

    payload.setdefault("industry", industry_en)
    payload.setdefault("pollutant", pollutant)
    payload.setdefault("cas", cas or None)
    payload["_qwen_blocks"] = raw_blocks
    return payload


def upsert_meta(conn, row: Dict) -> int:
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    cur = conn.execute(
        "SELECT id FROM LiteratureMeta WHERE pollutant_en=? AND "
        "(openalex_id=? OR (doi<>'' AND doi=?))",
        (row["pollutant_en"], row.get("openalex_id") or "", row.get("doi") or ""))
    hit = cur.fetchone()
    if hit:
        conn.execute("""
            UPDATE LiteratureMeta SET
              industry_id=?, industry_en=?, cas=?, doi=?, title=?, year=?, authors=?,
              openalex_id=?, is_oa=?, pdf_path=?, search_query=?, created_at=?
            WHERE id=?
        """, (
            row["industry_id"], row["industry_en"], row.get("cas"), row.get("doi"),
            row.get("title"), row.get("year"), row.get("authors"),
            row.get("openalex_id"), 1 if row.get("is_oa") else 0,
            row.get("pdf_path"), row.get("search_query"), now, hit[0],
        ))
        conn.commit()
        return int(hit[0])
    cur = conn.execute("""
        INSERT INTO LiteratureMeta
        (industry_id, industry_en, pollutant_en, cas, doi, title, year, authors,
         openalex_id, is_oa, pdf_path, search_query, created_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        row["industry_id"], row["industry_en"], row["pollutant_en"], row.get("cas"),
        row.get("doi"), row.get("title"), row.get("year"), row.get("authors"),
        row.get("openalex_id"), 1 if row.get("is_oa") else 0, row.get("pdf_path"),
        row.get("search_query"), now,
    ))
    conn.commit()
    return int(cur.lastrowid)


def save_qwen_text(conn, meta_id: int, blocks: List[tuple]) -> None:
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    for source, model, raw in blocks:
        conn.execute(
            "INSERT INTO LiteratureQwenText (meta_id, source, model, raw_text, created_at) "
            "VALUES (?,?,?,?,?)",
            (meta_id, source, model or "", raw, now))
    conn.commit()


CSV_COLUMNS = [
    "industry", "pollutant", "cas", "catalyst_type", "catalyst_dosage",
    "catalyst_dosage_g_l", "bubble_d_um", "k_app_1_per_min", "k1", "k2",
    "ph", "ozone_dose", "is_ozone_excess", "temperature_c", "doi",
    "year", "title", "pdf_available", "extraction_notes",
]


def harvest_one(conn, item: Dict, n_papers: int, csv_rows: List[Dict]) -> None:
    q = english_query(item["pollutant_en"], item["wastewater_en"])
    logger.info("检索 %s | %s", item["industry_en"], item["pollutant_en"])
    try:
        hits = search_openalex(q, n=max(n_papers * 3, 6))
    except OpenAlexBudgetError:
        raise
    except Exception as e:
        logger.error("OpenAlex 失败: %s", e)
        hits = []
    time.sleep(1.2)

    kept = 0
    for hit in hits:
        if kept >= n_papers:
            break
        pdf_path = ""
        dest = (RAW_LITERATURE_DIR / item["industry_id"] / _slug(item["pollutant_en"])
                / f"{_doi_slug(hit['doi'])}.pdf")
        got_pdf = False
        urls = list(hit.get("pdf_urls") or [])
        extra = unpaywall_pdf(hit.get("doi") or "")
        if extra and extra not in urls:
            urls.append(extra)
        for url in urls:
            if download_oa_pdf(url, dest):
                got_pdf = True
                pdf_path = str(dest)
                break
        meta = {
            **item,
            **hit,
            "pdf_path": pdf_path,
            "search_query": q,
            "is_oa": bool(hit.get("is_oa") or got_pdf),
        }
        meta_id = upsert_meta(conn, meta)
        text = extract_pdf_text(Path(pdf_path)) if got_pdf else ""
        images = []
        if got_pdf:
            img_dir = EXTRACTED_IMAGES_DIR / item["industry_id"] / _slug(item["pollutant_en"])
            ensure_dir(img_dir)
            images = extract_pdf_images(Path(pdf_path), img_dir)

        if got_pdf:
            payload = analyze_with_qwen(
                text, item["industry_en"], item["pollutant_en"],
                item.get("cas") or "", images)
            save_qwen_text(conn, meta_id, payload.pop("_qwen_blocks", []))
        else:
            payload = {
                "cas": item.get("cas"),
                "extraction_notes": "no OA PDF; bibliographic record only",
            }

        csv_rows.append({
            "industry": item["industry_en"],
            "pollutant": item["pollutant_en"],
            "cas": item.get("cas") or payload.get("cas"),
            "catalyst_type": _nullish(payload.get("catalyst_type")),
            "catalyst_dosage": _nullish(payload.get("catalyst_dosage")),
            "catalyst_dosage_g_l": _num(payload.get("catalyst_dosage_g_l")),
            "bubble_d_um": _num(payload.get("bubble_d_um")),
            "k_app_1_per_min": _num(payload.get("k_app_1_per_min")),
            "k1": _num(payload.get("k1")),
            "k2": _num(payload.get("k2")),
            "ph": _num(payload.get("ph")),
            "ozone_dose": _nullish(payload.get("ozone_dose")),
            "is_ozone_excess": payload.get("is_ozone_excess"),
            "temperature_c": _num(payload.get("temperature_c")),
            "doi": hit.get("doi"),
            "year": hit.get("year"),
            "title": hit.get("title"),
            "pdf_available": bool(got_pdf),
            "extraction_notes": _nullish(payload.get("extraction_notes")),
        })
        kept += 1
        logger.info("  %s oa_pdf=%s doi=%s", item["pollutant_en"], got_pdf, hit.get("doi"))

    if kept == 0:
        csv_rows.append({
            "industry": item["industry_en"],
            "pollutant": item["pollutant_en"],
            "cas": item.get("cas"),
            "catalyst_type": None, "catalyst_dosage": None,
            "catalyst_dosage_g_l": None, "bubble_d_um": None,
            "k_app_1_per_min": None, "k1": None, "k2": None,
            "ph": None, "ozone_dose": None, "is_ozone_excess": None,
            "temperature_c": None, "doi": None, "year": None,
            "title": None, "pdf_available": False,
            "extraction_notes": "no English OpenAlex hit",
        })


def write_csv(rows: List[Dict], path: Path) -> None:
    ensure_dir(path)
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(
        path, index=False, encoding="utf-8-sig")


def merge_into_master(job_rows: List[Dict], industries_en: List[str]) -> None:
    """把本轮行业写入总表, 先删掉同行业旧行, 避免覆盖其它行业。"""
    master = LITERATURE_KINETICS_CSV
    job_df = pd.DataFrame(job_rows, columns=CSV_COLUMNS)
    if master.exists():
        old = pd.read_csv(master)
        if "industry" in old.columns:
            old = old[~old["industry"].isin(industries_en)]
            out = pd.concat([old, job_df], ignore_index=True)
        else:
            out = job_df
    else:
        out = job_df
    ensure_dir(master)
    out.to_csv(master, index=False, encoding="utf-8-sig")


def _is_fake_miss(note) -> bool:
    return "no english openalex hit" in str(note or "").lower()


def _real_paper_count(df: pd.DataFrame, industry_en: str, pollutant: str) -> int:
    if df is None or df.empty:
        return 0
    g = df[(df["industry"] == industry_en) & (df["pollutant"] == pollutant)]
    if g.empty:
        return 0
    notes = g["extraction_notes"].fillna("").map(_is_fake_miss)
    return int((~notes).sum())


def run_harvest(industry_ids: List[str], n_pollutants: int, n_papers: int,
                out_csv=None, resume: bool = True) -> Path:
    ensure_project_dirs()
    save_catalog_csv()
    items: List[Dict] = []
    for ind in industry_ids:
        items.extend(pollutants_for(ind, n_pollutants))
    names_en = sorted({x["industry_en"] for x in items})
    out = Path(out_csv) if out_csv else (
        LITERATURE_KINETICS_CSV.parent / "kinetics_from_literature_coal_health.csv"
        if set(industry_ids) == {"coal_chemical", "healthcare_hospital"}
        else LITERATURE_KINETICS_CSV)
    existing = pd.read_csv(out) if (resume and out.exists()) else pd.DataFrame(
        columns=CSV_COLUMNS)
    csv_rows: List[Dict] = []
    if not existing.empty:
        keep = existing[~existing["extraction_notes"].fillna("").map(_is_fake_miss)]
        csv_rows = keep.to_dict("records")
        logger.info("续跑: 保留已有 %d 行, 去掉 429 假空行", len(csv_rows))
    conn = _connect()
    try:
        for item in items:
            n_have = _real_paper_count(pd.DataFrame(csv_rows) if csv_rows else existing,
                                       item["industry_en"], item["pollutant_en"])
            if resume and n_have >= n_papers:
                logger.info("跳过已完成 %s | %s (%d 篇)",
                            item["industry_en"], item["pollutant_en"], n_have)
                continue
            if resume and 0 < n_have < n_papers:
                logger.info("已有 %d 篇, 本种不再补扫 %s | %s",
                            n_have, item["industry_en"], item["pollutant_en"])
                continue
            try:
                harvest_one(conn, item, n_papers, csv_rows)
            except OpenAlexBudgetError as e:
                logger.error("%s", e)
                write_csv(csv_rows, out)
                merge_into_master(csv_rows, names_en)
                return out
            write_csv(csv_rows, out)
            merge_into_master(csv_rows, names_en)
            logger.info("进度 %d 行 -> %s", len(csv_rows), out.name)
    finally:
        conn.close()
    logger.info("本轮结束: %d 行, %s", len(csv_rows), out)
    return out


def main():
    parser = argparse.ArgumentParser(description="行业-污染物文献采集")
    parser.add_argument("--industry", nargs="+", default=["textile_dyeing"],
                        choices=sorted(INDUSTRIES.keys()))
    parser.add_argument("--n-pollutants", type=int, default=5)
    parser.add_argument("--n-papers", type=int, default=2)
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-resume", action="store_true",
                        help="不续跑, 从空表重扫")
    args = parser.parse_args()
    path = run_harvest(args.industry, args.n_pollutants, args.n_papers,
                       out_csv=args.out, resume=not args.no_resume)
    print(path)


if __name__ == "__main__":
    main()
