# -*- coding: utf-8 -*-
"""
模块1 -> 模块3 的 48 组输入补全。

不跑 Fluent。HRT、N、持气率、压降全部用 fluent_runner 里已有经验式,
与已跑通的 doe_01/03/04/05 公式侧一致。
"""

import math
import sys
from pathlib import Path

import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import DATABASE_DIR, PROJECT_ROOT, ensure_dir, get_logger
from module1_cfd.fluent_runner import (
    BED_POROSITY, estimate_gas_holdup, estimate_n_cstr, estimate_pressure_drop,
    tanks_in_series_rtd,
)

logger = get_logger("fill_cfd_m3")

DOE = DATABASE_DIR / "doe_flowfield_ml.csv"
OUT_CSV = DATABASE_DIR / "cfd_module3_inputs.csv"
OUT_HTML = PROJECT_ROOT / "48组模块3输入.html"


def _as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes", "y")


def effective_volume(h: float, d: float, has_bed: bool, bed_h: float) -> float:
    area = math.pi * (d / 2.0) ** 2
    vol = area * h
    if has_bed and bed_h > 0:
        bed = min(float(bed_h), float(h))
        vol -= area * bed * (1.0 - BED_POROSITY)
    return max(vol, 1e-9)


def fill_row(row: dict) -> dict:
    cid = str(row["case_id"])
    h = float(row["reactor_height"])
    d = float(row["reactor_diameter"])
    has_bed = _as_bool(row["has_catalyst"])
    bed = 0.0 if not has_bed else float(row.get("catalyst_bed_height") or 0.0)
    ql = float(row["liquid_flow_m3h"])
    qg = float(row["gas_flow_m3h"])
    vol = effective_volume(h, d, has_bed, bed)
    hrt_s = vol / max(ql / 3600.0, 1e-12)
    hrt_min = hrt_s / 60.0
    pb = estimate_pressure_drop(h, d, ql, qg, has_bed, bed)
    ug = pb["superficial_gas_velocity"]
    ul = pb["superficial_liquid_velocity"]
    n = estimate_n_cstr(h, d, ug, has_bed, bed)
    holdup = estimate_gas_holdup(ug)
    sigma = round(1.0 / math.sqrt(max(n, 1e-9)), 3)
    rtd = tanks_in_series_rtd(hrt_s, n)
    var = (hrt_s ** 2) / max(n, 1e-9)
    d_liq = float(row.get("liquid_inlet_diameter") or 0.1 * d)
    a_liq = math.pi * (d_liq / 2.0) ** 2
    v_liq_nozzle = (ql / 3600.0) / max(a_liq, 1e-9)
    return {
        "case_id": cid,
        "reactor_height": h,
        "reactor_diameter": d,
        "has_catalyst": has_bed,
        "catalyst_bed_height": bed,
        "liquid_flow_m3h": ql,
        "gas_flow_m3h": qg,
        "reactor_volume": round(vol, 6),
        "flow_rate": ql,
        "effective_volume_m3": round(vol, 6),
        "hrt_s": round(hrt_s, 2),
        "hrt_min": round(hrt_min, 3),
        "n_cstr": n,
        "sigma_over_tau": sigma,
        "rtd_variance_s2": round(var, 2),
        "gas_holdup": holdup,
        "pressure_hydrostatic_pa": pb["hydrostatic_pa"],
        "pressure_catalyst_bed_pa": pb["catalyst_bed_pa"],
        "pressure_distributor_pa": pb["distributor_pa"],
        "pressure_drop_pa": pb["total_pa"],
        "superficial_liquid_velocity_mh": round(ul * 3600, 2),
        "superficial_gas_velocity_ms": round(ug, 6),
        "velocity_liquid": round(v_liq_nozzle, 6),
        "velocity_gas": round(ug, 6),
        "aspect_HD": round(h / max(d, 1e-9), 3),
        "bed_frac": round(bed / h, 3) if has_bed else 0.0,
        "block": row.get("block"),
        "rtd_source": "empirical",
        "data_source": "module1_empirical_model",
        "rtd_f_end": rtd[-1]["F"] if rtd else None,
    }


def write_html(df: pd.DataFrame, path: Path) -> None:
    rows = []
    for _, r in df.iterrows():
        bed = "是" if bool(r["has_catalyst"]) else "否"
        rows.append(
            "<tr>"
            f"<td>{r['case_id']}</td><td>{r['reactor_height']:.2f}</td>"
            f"<td>{r['reactor_diameter']:.2f}</td><td>{bed}</td>"
            f"<td>{r['catalyst_bed_height']:.2f}</td>"
            f"<td>{r['liquid_flow_m3h']:.3f}</td>"
            f"<td>{r['effective_volume_m3']:.4f}</td>"
            f"<td>{r['hrt_min']:.2f}</td><td>{r['n_cstr']:.2f}</td>"
            f"<td>{r['sigma_over_tau']:.3f}</td>"
            f"<td>{r['gas_holdup']:.4f}</td>"
            f"<td>{r['pressure_drop_pa']:.1f}</td>"
            f"<td>{r['superficial_liquid_velocity_mh']:.2f}</td>"
            "</tr>"
        )
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>48 组模块3输入</title>
<style>
body {{ font-family: "Segoe UI","Microsoft YaHei",sans-serif; margin: 24px;
  color: #1a1a1a; background: #f7f8fa; }}
h1 {{ font-size: 1.35rem; }}
.meta, .note {{ color: #444; font-size: 0.92rem; line-height: 1.6; }}
.card {{ display: inline-block; background: #fff; border: 1px solid #e2e5ea;
  border-radius: 8px; padding: 12px 16px; margin: 6px 8px 6px 0; }}
.card .n {{ font-size: 1.4rem; font-weight: 700; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 0.84rem; }}
th, td {{ border: 1px solid #e2e5ea; padding: 5px 7px; text-align: center; }}
th {{ background: #eef2f7; }}
.warn {{ background: #fff4e5; border-left: 4px solid #e8912d; padding: 10px 14px;
  margin: 12px 0; font-size: 0.9rem; }}
code {{ background: #eef2f7; padding: 1px 5px; }}
</style>
</head>
<body>
<h1>模块1 经验模型补全 · 48 组给模块3</h1>
<p class="meta">CSV: data/database/cfd_module3_inputs.csv &nbsp;|&nbsp; 48/48 已填</p>
<div class="card"><div class="n">48</div>工况</div>
<div class="card"><div class="n">{df['hrt_min'].min():.1f}–{df['hrt_min'].max():.1f}</div>HRT min</div>
<div class="card"><div class="n">{df['n_cstr'].min():.2f}–{df['n_cstr'].max():.2f}</div>N-CSTR</div>
<div class="warn">
<b>数据模型（不跑 Fluent）</b><br/>
有效容积 V = πD²H/4；有床层时扣固体 (1−ε)V_bed，ε=0.45。<br/>
HRT = V / Q_L。<br/>
N = [1 + 0.55(H/D)^0.85] × (1 + 1.2 φ_bed) / (1 + 8 u_G)，下限 1。<br/>
持气率 ε_g = min(0.6 u_G^0.7, 0.35)。<br/>
压降 = ρgH + 布气局部损失 + Ergun 床层。<br/>
这些量已足够模块3 的 CRN（只要 HRT 与 N）。来源标记 empirical。
</div>
<table>
<thead>
<tr><th>Case</th><th>H</th><th>D</th><th>床层</th><th>床高</th><th>液量 m3/h</th>
<th>有效容积 m3</th><th>HRT min</th><th>N</th><th>σ/τ</th><th>持气率</th>
<th>压降 Pa</th><th>表观液速 m/h</th></tr>
</thead>
<tbody>
{''.join(rows)}
</tbody>
</table>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def main():
    doe = pd.read_csv(DOE)
    recs = [fill_row(r.to_dict()) for _, r in doe.iterrows()]
    df = pd.DataFrame(recs)
    ensure_dir(OUT_CSV)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    write_html(df, OUT_HTML)
    logger.info("48 组已写入 %s", OUT_CSV)
    print(OUT_CSV)
    print(OUT_HTML)
    print(df[["case_id", "hrt_min", "n_cstr"]].to_string(index=False))


if __name__ == "__main__":
    main()
