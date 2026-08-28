# -*- coding: utf-8 -*-
"""
模块1 主控批处理 (run_cfd_batch.py)

职责:
    读取 data/database/doe_cases.csv (DOE 工况表), 对每一行依次执行
    建模 -> 网格 -> 流体求解, 把宏观流场结果回写为
    data/database/cfd_batch_results.csv, 供模块3 做 CRN 解耦计算。

容错策略:
    单个 case 失败 (几何非法 / SCDM 崩溃 / 网格 OOM) 只记录 status=failed
    与错误信息, 绝不中断整批。批量造数据时最怕跑到第 7 个 case 挂掉全盘重来。

用法:
    python src/module1_cfd/run_cfd_batch.py                  # 跑全部 case
    python src/module1_cfd/run_cfd_batch.py --cases case_01 case_04
    python src/module1_cfd/run_cfd_batch.py --mock           # 强制离线 Mock
"""

import argparse
import logging
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import (
    CFD_RESULTS_CSV, DOE_CASES_CSV, PROJECT_ROOT, ensure_dir,
    ensure_project_dirs, get_logger,
)
from module1_cfd.fluent_runner import run_fluent
from module1_cfd.geom_builder import build_geometry
from module1_cfd.mesh_generator import generate_mesh

logger = get_logger("run_cfd_batch")

HTML_REPORT_PATH = PROJECT_ROOT / "预计算结果文件.html"

# DOE 表必须具备的列 (与 CFD cases.txt 一致)
REQUIRED_COLUMNS = [
    "case_id", "reactor_height", "reactor_diameter",
    "gas_inlet_diameter", "liquid_inlet_diameter",
    "has_catalyst", "catalyst_bed_height",
    "liquid_flow_m3h", "gas_flow_m3h",
]


def _as_bool(value) -> bool:
    """CSV 里的 True/False 可能是字符串、数字或布尔, 统一转 bool。"""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "y")


_STALE_PROCESS_IMAGES = (
    "fluent.exe",
    "fl_mpi2140.exe",
    "AnsysPrimeServer.exe",
    "PrimeServer.exe",
)


def _cleanup_stale_solvers() -> None:
    """清掉上次崩溃残留的 Fluent/Prime, 避免端口占用后整批卡死。"""
    if os.environ.get("OZONATION_CLEAN_STALE", "1").strip().lower() in (
            "0", "false", "no"):
        return
    if os.name != "nt":
        return
    for image in _STALE_PROCESS_IMAGES:
        try:
            subprocess.run(
                ["taskkill", "/F", "/IM", image, "/T"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=20, check=False)
        except Exception:
            pass


def load_doe(csv_path=None) -> pd.DataFrame:
    """读取 DOE 工况表并校验列完整性。"""
    path = Path(csv_path) if csv_path else DOE_CASES_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"未找到 DOE 工况表: {path}\n"
            "请将 CFD cases.txt 的内容另存为该 CSV。")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"DOE 工况表缺少列: {missing}")
    logger.info("载入 DOE 工况表 %s, 共 %d 个 case", path.name, len(df))
    return df


def run_single_case(row: Dict, mock: Optional[bool] = None) -> Dict:
    """
    执行单个 case: 建模 -> 网格 -> 求解。

    返回一行结果字典 (含 status)。异常由调用方统一捕获。
    """
    case_id = str(row["case_id"])
    has_catalyst = _as_bool(row["has_catalyst"])
    bed = float(row.get("catalyst_bed_height") or 0.0)
    # CSV 中 has_catalyst=False 时床层高度写 0, 显式清零避免误传
    if not has_catalyst:
        bed = 0.0

    t0 = time.time()
    logger.info("[%s] 步骤 1/3 几何建模", case_id)
    geo = build_geometry(
        reactor_height=float(row["reactor_height"]),
        reactor_diameter=float(row["reactor_diameter"]),
        gas_inlet_diameter=float(row["gas_inlet_diameter"]),
        liquid_inlet_diameter=float(row["liquid_inlet_diameter"]),
        has_catalyst=has_catalyst,
        catalyst_bed_height=bed,
        case_id=case_id,
        mock=mock,
        # 几何保持单体。床层阻力在 Fluent 里按 Y 坐标把单元分离成
        # catalyst zone 后再加多孔, 避免切体后 scdocx 网格失败。
        split_catalyst=False)

    logger.info("[%s] 步骤 2/3 网格划分", case_id)
    mesh = generate_mesh(
        reactor_height=float(row["reactor_height"]),
        reactor_diameter=float(row["reactor_diameter"]),
        gas_inlet_diameter=float(row["gas_inlet_diameter"]),
        liquid_inlet_diameter=float(row["liquid_inlet_diameter"]),
        has_catalyst=has_catalyst,
        geometry_path=geo["step"],
        case_id=case_id,
        mock=mock)

    logger.info("[%s] 步骤 3/3 流体求解", case_id)
    flow = run_fluent(
        reactor_height=float(row["reactor_height"]),
        reactor_diameter=float(row["reactor_diameter"]),
        liquid_flow_m3h=float(row["liquid_flow_m3h"]),
        gas_flow_m3h=float(row["gas_flow_m3h"]),
        has_catalyst=has_catalyst,
        catalyst_bed_height=bed,
        effective_volume_m3=geo.get("volume_m3"),
        gas_inlet_diameter=float(row["gas_inlet_diameter"]),
        liquid_inlet_diameter=float(row["liquid_inlet_diameter"]),
        mesh_path=mesh["mesh_path"],
        mesh_unit_scale=mesh.get("unit_scale", 1000.0),
        case_id=case_id,
        mock=mock)

    elapsed = time.time() - t0
    sizing = mesh.get("sizing", {})
    pb = flow["pressure_breakdown"]
    # 停留时间分布的相对离散度 σ/τ = 1/√N。比 N 本身更直观:
    # 0 为理想平推流, 1 为全混釜, 数值即"停留时间散布占平均值的比例"。
    sigma_over_tau = round(1.0 / math.sqrt(max(flow["n_cstr"], 1e-9)), 3)
    return {
        "case_id": case_id,
        "status": "ok",
        "error": "",
        "reactor_height": float(row["reactor_height"]),
        "reactor_diameter": float(row["reactor_diameter"]),
        "gas_inlet_diameter": float(row["gas_inlet_diameter"]),
        "liquid_inlet_diameter": float(row["liquid_inlet_diameter"]),
        "has_catalyst": has_catalyst,
        "catalyst_bed_height": bed,
        "liquid_flow_m3h": float(row["liquid_flow_m3h"]),
        "gas_flow_m3h": float(row["gas_flow_m3h"]),
        "effective_volume_m3": geo.get("volume_m3"),
        "mesh_volume_m3": sizing.get("volume_m3"),
        "mesh_max_size_mm": round(sizing.get("max_size", 0.0) * 1000, 2),
        "mesh_min_size_mm": round(sizing.get("min_size", 0.0) * 1000, 2),
        "mesh_cells_estimated": sizing.get("estimated_cells"),
        "mesh_cells_actual": sizing.get("actual_cells"),
        # ---- 模块3 CRN 求解的直接输入 ----
        "hrt_s": flow["hrt_s"],
        "hrt_min": flow["hrt_min"],
        "n_cstr": flow["n_cstr"],
        "rtd_source": flow.get("rtd_source", "empirical"),
        "sigma_over_tau": sigma_over_tau,
        "rtd_variance_s2": flow["rtd_variance_s2"],
        "gas_holdup": flow["gas_holdup"],
        # ---- 压降分项: 前四项相加即 pressure_drop_pa ----
        "pressure_hydrostatic_pa": pb.get("hydrostatic_pa"),
        "pressure_catalyst_bed_pa": pb.get("catalyst_bed_pa"),
        "pressure_distributor_pa": pb.get("distributor_pa"),
        "pressure_fluent_friction_pa": pb.get("flow_pa"),
        "pressure_drop_pa": flow["pressure_drop_pa"],
        "pressure_source": pb.get("source", "empirical"),
        # ---- 表观速度 (空塔截面折算), 用于核对流速是否落在工程常用区间 ----
        "superficial_liquid_velocity_ms": pb.get("superficial_liquid_velocity"),
        "superficial_liquid_velocity_mh": round(
            (pb.get("superficial_liquid_velocity") or 0.0) * 3600, 2),
        "superficial_gas_velocity_ms": pb.get("superficial_gas_velocity"),
        # ---- 接管内流速 (进口边界条件用值), 与上面的表观速度不是一回事 ----
        "velocity_liquid": flow.get("velocity_liquid"),
        "velocity_gas": flow.get("velocity_gas"),
        # DOE 表自带的标称去除率, 人工设定值, 不参与本模块任何计算,
        # 仅留作模块3 CRN 算出结果后的对照基准
        "reference_cod_removal_rate": row.get("simulated_cod_removal_rate"),
        "geometry_file": geo["step"],
        "mesh_file": mesh["mesh_path"],
        "rtd_csv": flow["rtd_csv"],
        "fluent_case_file": flow.get("case_file", ""),
        "geometry_mock": geo.get("mock"),
        "mesh_mock": mesh.get("mock"),
        "solver_mock": flow.get("mock"),
        "elapsed_s": round(elapsed, 2),
    }


def _failed_row(row: Dict, error: str) -> Dict:
    """构造失败记录, 保留输入参数便于事后复现。"""
    return {
        "case_id": str(row.get("case_id", "unknown")),
        "status": "failed",
        "error": error[:500],
        "reactor_height": row.get("reactor_height"),
        "reactor_diameter": row.get("reactor_diameter"),
        "gas_inlet_diameter": row.get("gas_inlet_diameter"),
        "liquid_inlet_diameter": row.get("liquid_inlet_diameter"),
        "has_catalyst": _as_bool(row.get("has_catalyst")),
        "catalyst_bed_height": row.get("catalyst_bed_height"),
        "liquid_flow_m3h": row.get("liquid_flow_m3h"),
        "gas_flow_m3h": row.get("gas_flow_m3h"),
        "reference_cod_removal_rate": row.get("simulated_cod_removal_rate"),
    }


def run_batch(
    doe_csv=None,
    output_csv=None,
    only_cases: Optional[List[str]] = None,
    mock: Optional[bool] = None,
) -> pd.DataFrame:
    """
    批量执行全部 case 并把结果写盘。

    only_cases: 仅跑指定 case_id (调试用)
    mock:       None=自动判断有无 Ansys, True=强制离线
    """
    ensure_project_dirs()
    os.environ.setdefault("PYFLUENT_LOGGING", "0")
    for name in ("ansys", "ansys.fluent", "ansys.fluent.core",
                 "ansys.meshing", "pyfluent"):
        logging.getLogger(name).setLevel(logging.ERROR)
    _cleanup_stale_solvers()
    df = load_doe(doe_csv)
    if only_cases:
        df = df[df["case_id"].astype(str).isin(only_cases)]
        logger.info("按 --cases 过滤后剩余 %d 个 case", len(df))

    out_path = Path(output_csv) if output_csv else CFD_RESULTS_CSV
    ensure_dir(out_path)
    records: List[Dict] = []
    for _, raw in df.iterrows():
        row = raw.to_dict()
        case_id = str(row.get("case_id"))
        try:
            records.append(run_single_case(row, mock=mock))
            logger.info("[%s] 完成", case_id)
        except Exception as e:
            logger.error("[%s] 失败: %s", case_id, e)
            logger.debug(traceback.format_exc())
            records.append(_failed_row(row, f"{type(e).__name__}: {e}"))
        result_df = pd.DataFrame(records)
        result_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        write_html_report(result_df)

    result_df = pd.DataFrame(records)

    ok = int((result_df["status"] == "ok").sum()) if not result_df.empty else 0
    logger.info("批处理结束: 成功 %d / 共 %d, 结果写入 %s",
                ok, len(result_df), out_path)

    html_path = write_html_report(result_df)
    logger.info("HTML 报告: %s", html_path)
    return result_df


def _fmt(v, digits=3):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def write_html_report(df: pd.DataFrame, html_path=None) -> Path:
    """把批处理结果写成可离线打开的 HTML 报告。"""
    path = Path(html_path) if html_path else HTML_REPORT_PATH
    ensure_dir(path)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    ok = int((df["status"] == "ok").sum()) if not df.empty else 0
    total = len(df)
    real_solver = 0
    if "solver_mock" in df.columns:
        real_solver = int(((df["status"] == "ok") & (df["solver_mock"] == False)).sum())

    # 数据完整性提示: 失败 case 与旧版 CSV 都会让下方表格出现空列,
    # 顶部显式标注, 避免读者把不完整的结果当成有效数据
    warnings = []
    if total - ok > 0:
        failed_ids = ", ".join(
            str(r.get("case_id")) for _, r in df.iterrows()
            if str(r.get("status")) != "ok")
        warnings.append(f"有 {total - ok} 个 case 未成功 ({failed_ids}), "
                        "其数据缺失, 汇总统计不代表完整工况集。")
    if "pressure_catalyst_bed_pa" not in df.columns:
        warnings.append("结果 CSV 为旧版本, 缺少压降分项与表观流速字段, "
                        "相关列显示为占位符; 需重跑批处理后才能填充。")
    warn_html = ""
    if warnings:
        items = "".join(f"<li>{w}</li>" for w in warnings)
        warn_html = f'<div class="warn"><b>数据完整性提示</b><ul>{items}</ul></div>'

    mesh_rows = []
    for _, r in df.iterrows():
        if str(r.get("status")) != "ok":
            continue
        actual = r.get("mesh_cells_actual")
        actual_txt = _fmt(actual, 0) if actual not in (None, "", 0) else "-"
        mesh_rows.append(
            "<tr>"
            f"<td>{r.get('case_id')}</td>"
            f"<td>{_fmt(r.get('mesh_volume_m3'), 3)}</td>"
            f"<td>{_fmt(r.get('mesh_max_size_mm'), 1)}</td>"
            f"<td>{_fmt(r.get('mesh_min_size_mm'), 1)}</td>"
            f"<td>{_fmt(r.get('mesh_cells_estimated'), 0)}</td>"
            f"<td>{actual_txt}</td>"
            "</tr>"
        )

    rows_html = []
    for _, r in df.iterrows():
        status = str(r.get("status", ""))
        badge = "ok" if status == "ok" else "fail"
        mock_tag = ""
        if status == "ok" and bool(r.get("solver_mock", True)):
            mock_tag = ' <span class="mock">Mock</span>'
        elif status == "ok":
            mock_tag = ' <span class="real">Fluent</span>'
        err = r.get("error")
        err = "" if err is None or pd.isna(err) else str(err)
        err_cell = f'<td class="err">{err}</td>' if err else "<td></td>"
        rows_html.append(
            f"<tr class='{badge}'>"
            f"<td>{r.get('case_id','')}{mock_tag}</td>"
            f"<td>{status}</td>"
            f"<td>{_fmt(r.get('reactor_height'), 2)}</td>"
            f"<td>{_fmt(r.get('reactor_diameter'), 2)}</td>"
            f"<td>{_fmt(r.get('has_catalyst'), 0)}</td>"
            f"<td>{_fmt(r.get('catalyst_bed_height'), 2)}</td>"
            f"<td>{_fmt(r.get('liquid_flow_m3h'), 2)}</td>"
            f"<td>{_fmt(r.get('gas_flow_m3h'), 2)}</td>"
            f"<td>{_fmt(r.get('effective_volume_m3'), 4)}</td>"
            f"<td>{_fmt(r.get('superficial_liquid_velocity_mh'), 2)}</td>"
            f"<td>{_fmt(r.get('hrt_min'), 2)}</td>"
            f"<td>{_fmt(r.get('n_cstr'), 2)}</td>"
            f"<td>{_fmt(r.get('sigma_over_tau'), 3)}</td>"
            f"<td>{_fmt(r.get('gas_holdup'), 4)}</td>"
            f"<td>{_fmt(r.get('reference_cod_removal_rate'), 2)}</td>"
            f"<td>{_fmt(r.get('elapsed_s'), 1)}</td>"
            f"{err_cell}"
            f"</tr>"
        )

    # 压降分项单独成表: 前四项相加即总压降, 逐项列出便于核对来源与量级
    pressure_rows = []
    for _, r in df.iterrows():
        if str(r.get("status")) != "ok":
            continue
        src = str(r.get("pressure_source") or "empirical")
        src_txt = ('<span class="real">经验式+Fluent</span>'
                   if "fluent" in src else '<span class="mock">仅经验式</span>')
        pressure_rows.append(
            "<tr>"
            f"<td>{r.get('case_id')}</td>"
            f"<td>{_fmt(r.get('pressure_hydrostatic_pa'), 1)}</td>"
            f"<td>{_fmt(r.get('pressure_catalyst_bed_pa'), 2)}</td>"
            f"<td>{_fmt(r.get('pressure_distributor_pa'), 2)}</td>"
            f"<td>{_fmt(r.get('pressure_fluent_friction_pa'), 2)}</td>"
            f"<td><b>{_fmt(r.get('pressure_drop_pa'), 1)}</b></td>"
            f"<td>{src_txt}</td>"
            "</tr>"
        )

    file_rows = []
    for _, r in df.iterrows():
        if str(r.get("status")) != "ok":
            continue
        file_rows.append(
            "<tr>"
            f"<td>{r.get('case_id')}</td>"
            f"<td>{Path(str(r.get('geometry_file') or '')).name or '-'}</td>"
            f"<td>{Path(str(r.get('mesh_file') or '')).name or '-'}</td>"
            f"<td>{Path(str(r.get('rtd_csv') or '')).name or '-'}</td>"
            f"<td>{Path(str(r.get('fluent_case_file') or '')).name or '-'}</td>"
            "</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>CFD 批处理结果报告</title>
<style>
body {{ font-family: "Segoe UI", "Microsoft YaHei", sans-serif; margin: 24px; color: #1a1a1a; background: #f7f8fa; }}
h1 {{ font-size: 1.5rem; margin-bottom: 0.2rem; }}
h2 {{ font-size: 1.15rem; margin-top: 2rem; border-bottom: 1px solid #ddd; padding-bottom: 4px; }}
.meta {{ color: #555; margin-bottom: 1.5rem; }}
.cards {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 1rem 0 1.5rem; }}
.card {{ background: #fff; border: 1px solid #e2e5ea; border-radius: 8px; padding: 14px 18px; min-width: 140px; }}
.card .n {{ font-size: 1.6rem; font-weight: 700; }}
.card .l {{ font-size: 0.85rem; color: #666; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 0.9rem; }}
th, td {{ border: 1px solid #e2e5ea; padding: 6px 8px; text-align: center; }}
th {{ background: #eef2f7; }}
tr.fail {{ background: #fff5f5; }}
.err {{ text-align: left; color: #a33; max-width: 280px; word-break: break-all; }}
.mock {{ background: #fff3cd; color: #856404; padding: 1px 6px; border-radius: 4px; font-size: 0.75rem; }}
.real {{ background: #d4edda; color: #155724; padding: 1px 6px; border-radius: 4px; font-size: 0.75rem; }}
.note {{ color: #666; font-size: 0.9rem; line-height: 1.6; }}
.warn {{ background: #fff4e5; border: 1px solid #f0c48a; border-left: 4px solid #e8912d;
  border-radius: 6px; padding: 10px 16px; margin: 1rem 0; color: #7a4a12; font-size: 0.9rem; }}
.warn ul {{ margin: 6px 0 0; padding-left: 20px; }}
</style>
</head>
<body>
<h1>催化臭氧氧化反应器 CFD 批处理结果</h1>
<p class="meta">生成时间: {now} &nbsp;|&nbsp; 数据源: doe_flowfield_ml.csv &nbsp;|&nbsp; HRT/N 来自公式, 未开示踪</p>

<div class="cards">
  <div class="card"><div class="n">{total}</div><div class="l">总案例数</div></div>
  <div class="card"><div class="n">{ok}</div><div class="l">成功</div></div>
  <div class="card"><div class="n">{total - ok}</div><div class="l">失败</div></div>
  <div class="card"><div class="n">{real_solver}</div><div class="l">真实 Fluent 求解</div></div>
</div>
{warn_html}

<h2>工况与流场特征</h2>
<p class="note">
<b>有效水容积</b>已扣除催化剂骨架体积 (床层按 0.45 空隙率折算, 即 55% 体积被固体占据),
<b>HRT</b> = 有效水容积 / 进液流量, 因此同尺寸下含催化剂工况的 HRT 反而更短, 属正常。<br/>
<b>表观液速</b>按空塔截面折算 (流量/塔截面积), 工程常用区间约 5~20 m/h, 可据此判断 DOE 流量是否偏离实际。<br/>
<b>N-CSTR</b> 为等效串联全混釜数, 衡量返混: 1 为全混釜, 越大越接近平推流。
<b>σ/τ</b> = 1/√N 是停留时间的相对离散度, 0 为理想平推流, 1 为全混釜, 比 N 更直观。<br/>
<b>DOE 标称去除率</b>取自工况表 simulated_cod_removal_rate, 是人工设定值,
不参与本模块任何计算 (本轮为气液双相流场, 无化学反应), 仅留作模块3 算出结果后的对照基准。<br/>
<b>耗时</b>为该 case 的墙钟总时间, 含 SCDM 建模、Prime 网格、Fluent 求解全过程, 是流程性能指标而非物理量。
</p>
<table>
<thead>
<tr>
<th>Case</th><th>状态</th><th>H (m)</th><th>D (m)</th><th>催化剂</th><th>床层 (m)</th>
<th>液流量 (m3/h)</th><th>气流量 (m3/h)</th>
<th>有效水容积 (m3)</th><th>表观液速 (m/h)</th>
<th>HRT (min)</th><th>N-CSTR</th><th>σ/τ</th><th>持气率</th>
<th>DOE 标称去除率</th><th>耗时 (s)</th><th>错误</th>
</tr>
</thead>
<tbody>
{''.join(rows_html)}
</tbody>
</table>

<h2>压降分项</h2>
<p class="note">
前四列相加即总压降。<b>静液柱</b> ρgH 是塔内水柱的静压, 占绝对主导;
<b>催化剂床</b>按 Ergun 式计算 (空隙率 0.45, 颗粒当量直径 3 mm), 与表观液速强相关,
流速低时该项只有几十 Pa 属正常; <b>布气板</b>为局部阻力损失;
<b>Fluent 空塔摩擦</b>取自进出液口总压的面积加权平均之差, 由于求解未开重力且几何中没有
多孔介质区, 它只反映空塔沿程摩擦, 不含静液柱与床层阻力, 数值极小属正常。<br/>
选泵扬程应以总压降为准; 若需单独评估床层阻力随流速的变化, 看催化剂床一列。
</p>
<table>
<thead><tr><th>Case</th><th>静液柱 (Pa)</th><th>催化剂床 Ergun (Pa)</th>
<th>布气板 (Pa)</th><th>Fluent 空塔摩擦 (Pa)</th><th>总压降 (Pa)</th><th>来源</th></tr></thead>
<tbody>
{''.join(pressure_rows) if pressure_rows else '<tr><td colspan="7">无成功产物</td></tr>'}
</tbody>
</table>

<h2>网格划分 (总单元数上限 20 万)</h2>
<p class="note">尺寸由流体域体积反推: h = (C·V / N上限)^(1/3), C 为单位体积四面体数系数 (取 10);
min = max/3 且保证进液口至少跨 4 个单元。</p>
<table>
<thead><tr><th>Case</th><th>流体域体积 (m3)</th><th>最大尺寸 (mm)</th><th>最小尺寸 (mm)</th>
<th>预估单元数</th><th>实际单元数</th></tr></thead>
<tbody>
{''.join(mesh_rows) if mesh_rows else '<tr><td colspan="6">无成功产物</td></tr>'}
</tbody>
</table>

<h2>产物文件</h2>
<table>
<thead><tr><th>Case</th><th>几何</th><th>网格</th><th>RTD CSV</th><th>Fluent Case</th></tr></thead>
<tbody>
{''.join(file_rows) if file_rows else '<tr><td colspan="5">无成功产物</td></tr>'}
</tbody>
</table>

<h2>计算方法与建模假设</h2>
<div class="note">
<p><b>流程</b>: SCDM 参数化建模 (IronPython) → PyPrimeMesh 四面体网格 →
Fluent 稳态 Eulerian 双相 (water-liquid + air) + k-epsilon standard, 重力 -Y。</p>
<p><b>网格尺寸</b>: 划分前先按流体域体积反算, 保证总单元数不超过 20 万。
特征尺寸 h = (C·V / N上限)^(1/3), 其中 C 为单位体积内四面体数 (本模型实测约 9~10);
最小尺寸取 h/3 并保证进液口至少跨 4 个单元。生成后实测单元数若超限会自动放粗重划。</p>
<p><b>边界条件</b>: 进液口为水相速度进口, 进气口为气相速度进口 (Eulerian);
出液口、出气口均为压力出口。速度写在各相上。进气口为塔底整面, 截面积按塔径计算。
网格单位由几何文件判定, 毫米网格读入 Fluent 后缩放到米。</p>
<p><b>压降构成</b>: 开重力后 Fluent 进出口压差已含静液柱与床层多孔阻力,
该值直接作为总压降, 不再与经验式相加。经验分项仍列出供对照。</p>
<p><b>催化剂床层</b>: 几何保持单体。Fluent 按 Y 把
(H−床层高) 到 H 之间的单元分离为 catalyst zone, 只在该区加多孔
(ε=0.45, Ergun 粘性/惯性阻力, dp=3 mm)。空塔不开多孔。
N-CSTR 仍用经验关联式, 供模块3 使用。</p>
<p><b>催化剂的作用不体现在本模块</b>: 本轮只给出流态与容积的变化, 而这两者在同一反应
速率下对含催化剂工况其实是净不利的 (容积被骨架占去使 HRT 缩短, 其损失超过 N 提高带来的
收益)。催化剂的真实价值在于提高反应速率常数 k, 需由模块2 从文献提取催化/非催化条件下的
动力学参数, 再交模块3 合并计算才能体现。</p>
<p><b>下游用途</b>: 交给模块3 CRN 求解的字段为 HRT (hrt_s / hrt_min)、等效釜数 (n_cstr)、
停留时间分布方差 (rtd_variance_s2) 与逐 case 的 RTD 曲线 CSV; 有效水容积与持气率供物料
衡算校核。全部字段见 data/database/cfd_batch_results.csv。</p>
<p>标注 <span class="real">Fluent</span> 表示该工况由真实 Ansys 求解;
<span class="mock">Mock</span> 表示回退到经验公式。</p>
</div>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")
    return path


def _parse_args():
    parser = argparse.ArgumentParser(description="CFD 批量自动化计算")
    parser.add_argument("--doe", default=None, help="DOE 工况表 CSV 路径")
    parser.add_argument("--out", default=None, help="结果 CSV 输出路径")
    parser.add_argument("--cases", nargs="*", default=None, help="仅执行指定 case_id")
    parser.add_argument("--mock", action="store_true", help="强制离线 Mock 模式")
    parser.add_argument("--html-only", action="store_true",
                        help="仅根据已有 CSV 重新生成 HTML")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.html_only:
        csv_path = Path(args.out) if args.out else CFD_RESULTS_CSV
        frame = pd.read_csv(csv_path)
        path = write_html_report(frame)
        print(f"HTML: {path}")
    else:
        frame = run_batch(doe_csv=args.doe, output_csv=args.out,
                          only_cases=args.cases, mock=True if args.mock else None)
        cols = ["case_id", "status", "hrt_min", "n_cstr", "pressure_drop_pa",
                "solver_mock", "elapsed_s"]
        print(frame[[c for c in cols if c in frame.columns]].to_string(index=False))
        print(f"HTML: {HTML_REPORT_PATH}")
