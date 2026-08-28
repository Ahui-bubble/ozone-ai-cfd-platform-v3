# -*- coding: utf-8 -*-
"""
模块1 网格划分 (mesh_generator.py)

职责:
    读取 SCDM 导出的反应器几何, 用 PyPrimeMesh 生成面网格 + 体网格,
    按坐标打边界标签 (gasinlet / liquidinlet / liquidoutlet / gasoutlet),
    导出 Fluent Case (.cas.h5) 到 cfd_workspace/mesh/。

两个必须注意的坑:
    1. CAD 体网格成功后仍保留拓扑, 需 delete_topology 才会出现 cell zonelets;
       而 delete_topology 会清掉先前的面标签, 因此建 Zone 前必须重新打标签。
    2. 含催化剂的多体模型不要 merge_parts, 共享分界面会让 AutoMesh 失败。

离线模式:
    未安装 ansys-meshing-prime 或几何为 mock 时, 自动写出网格参数摘要占位,
    保证批处理闭环可在无 Ansys 环境下跑通。
"""

import math
import os
import re
import socket
import sys
from pathlib import Path
from typing import Dict, Optional

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import MESH_DIR, ensure_dir, get_logger

logger = get_logger("mesh_generator")

EXPECTED_LABELS = ["gasinlet", "liquidinlet", "liquidoutlet", "gasoutlet"]
CUT_DEPTH_M = 0.05
NOZZLE_EXTRA_M = 0.05

# 体网格总数上限 (设计约束): 非结构化四面体网格不超过 20 万
MAX_VOLUME_CELLS = 200000
# 单位体积内四面体单元数系数: 特征尺寸 h 的 tet 网格 N ≈ TET_PER_CUBE * V / h³
# 理论值约 6 (正四面体体积 h³/(6√2)), 但 Prime 实际填充更密, 本模型实测约 9.1,
# 取 10.0 让首轮尺寸即落在上限内, 避免反复重划
TET_PER_CUBE = 10.0
# 面网格最小尺寸下限, 避免接管处过密把单元数吃光
MIN_FACE_SIZE_M = 0.005
# 生成后实测超标时的放粗上限次数
MAX_REMESH_ROUNDS = 3


def _is_oom(err) -> bool:
    msg = str(err).lower()
    return ("out of memory" in msg or "bad allocation" in msg
            or ("memory" in msg and "insufficient" in msg))


def reactor_volume(H, D, gas_inlet_diameter, liquid_inlet_diameter) -> float:
    """
    反应器流体域体积 (m³): 主塔 + 出气凸台 (直径=塔径) + 两根侧接管。

    催化剂床层不扣除 —— 床层区同样要划网格参与求解, 只是后续设为多孔介质。
    """
    R = D / 2.0
    r_liq = liquid_inlet_diameter / 2.0
    tower = math.pi * R ** 2 * H
    gas_stub = math.pi * R ** 2 * CUT_DEPTH_M              # 顶部出气凸台, 直径=塔径
    nozzle_len = R + NOZZLE_EXTRA_M
    nozzles = 2.0 * math.pi * r_liq ** 2 * nozzle_len      # 进液 + 出液接管
    return tower + gas_stub + nozzles


def size_for_cell_limit(volume_m3: float, cell_limit: int = MAX_VOLUME_CELLS) -> float:
    """
    由体积和单元数上限反推四面体特征尺寸: h = (TET_PER_CUBE·V / N_limit)^(1/3)。
    """
    return float((TET_PER_CUBE * volume_m3 / max(cell_limit, 1)) ** (1.0 / 3.0))


def estimate_cells(volume_m3: float, max_size: float) -> int:
    """按特征尺寸预估四面体单元总数。"""
    return int(TET_PER_CUBE * volume_m3 / max(max_size ** 3, 1e-12))


def plan_mesh_sizing(H, D, gas_inlet_diameter, liquid_inlet_diameter,
                     cell_limit: int = MAX_VOLUME_CELLS) -> Dict:
    """
    以"体网格总数不超过 cell_limit"为硬约束反推网格尺寸。

    max_size 由体积直接反算, min_size 取 max_size/3 并保证进液口
    至少有 4 个单元跨度 (否则接管内流动分辨不出来)。
    """
    volume = reactor_volume(H, D, gas_inlet_diameter, liquid_inlet_diameter)
    max_size = size_for_cell_limit(volume, cell_limit)

    # 接管分辨率下限: 液口直径至少跨 4 个单元
    min_size = max_size / 3.0
    min_size = min(min_size, liquid_inlet_diameter / 4.0)
    min_size = max(min_size, MIN_FACE_SIZE_M)
    # min 不得反超 max
    min_size = min(min_size, max_size)

    return {
        "volume_m3": round(volume, 4),
        "min_size": min_size,
        "max_size": max_size,
        "cell_limit": cell_limit,
        "estimated_cells": estimate_cells(volume, max_size),
    }


# =====================================================================
# PyPrimeMesh 辅助: 单位判定与按坐标打标签
# =====================================================================
def _face_boxes(model):
    """
    收集全部面片的包围盒 (part, zonelet, (xmin,ymin,zmin,xmax,ymax,zmax))。

    Prime 未提供面片形心接口, 包围盒既能给出位置也能给出延展方向,
    后者是区分"接管端面"与"接管侧壁"的关键 —— 端面在法向退化成一片。
    """
    boxes = []
    try:
        from ansys.meshing import prime
        su = prime.SurfaceUtilities(model)
    except Exception as e:
        logger.warning("SurfaceUtilities 不可用: %s", e)
        return boxes

    for part in model.parts:
        try:
            zonelets = list(part.get_face_zonelets())
        except Exception:
            zonelets = []
        for fz in zonelets:
            try:
                r = su.get_bounding_box_of_zonelets([fz])
                b = getattr(r, "bounding_box", r)
                boxes.append((part, fz, (
                    float(b.xmin), float(b.ymin), float(b.zmin),
                    float(b.xmax), float(b.ymax), float(b.zmax))))
            except Exception:
                continue
    return boxes


def _face_centroids(model):
    """面片包围盒中心 (part, zonelet, x, y, z)。"""
    return [(part, fz, (b[0] + b[3]) / 2.0, (b[1] + b[4]) / 2.0,
             (b[2] + b[5]) / 2.0) for part, fz, b in _face_boxes(model)]


_STEP_POINT_RE = re.compile(r"CARTESIAN_POINT\s*\(\s*'[^']*'\s*,\s*\(([^)]*)\)")


def cad_unit_scale(cad_path, H_m: float) -> Optional[float]:
    """
    直接从 STEP 文件判定坐标单位, 返回 1.0 (米) 或 1000.0 (毫米); 判不出返回 None。

    SCDM 导出的 STEP 头部声明 SI_UNIT(.MILLI.,.METRE.), 坐标即毫米数值。
    这一步必须在导入 Prime 之前完成: CAD 刚导入时只有拓扑面, 拿不到
    face zonelet 也拿不到包围盒, 一旦按米处理就会用小 1000 倍的尺寸
    去划毫米级模型, 面网格瞬间把 Prime 内存打爆。
    """
    p = Path(cad_path)
    if p.suffix.lower() not in (".stp", ".step"):
        return None
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        logger.warning("读取 STEP 判定单位失败: %s", e)
        return None

    ys = []
    for coords in _STEP_POINT_RE.findall(text):
        parts = coords.split(",")
        if len(parts) != 3:
            continue
        try:
            ys.append(float(parts[1]))
        except ValueError:
            continue
    if not ys:
        return None

    span = max(ys) - min(ys)
    if span <= 0:
        return None
    err_m = abs(span - H_m) / max(H_m, 1e-6)
    err_mm = abs(span - H_m * 1000.0) / max(H_m * 1000.0, 1e-6)
    scale = 1000.0 if err_mm < err_m else 1.0
    logger.info("STEP 单位判定: %s (y跨度=%.4g, 设计高度=%.3f m)",
                "毫米" if scale > 1 else "米", span, H_m)
    return scale


def _model_y_span(model) -> float:
    """取模型 Y 方向跨度; 无面片 (CAD 刚导入, 仍是拓扑) 时返回 0。"""
    pts = _face_centroids(model)
    if not pts:
        return 0.0
    ys = [p[3] for p in pts]
    return max(ys) - min(ys)


def _detect_unit_scale(model, H_m: float, fallback: Optional[float] = None) -> float:
    """
    返回把米制设计尺寸换算到模型坐标的系数 (1.0=米, 1000.0=毫米)。

    fallback 通常来自 cad_unit_scale(), 在模型尚无几何量可测时兜底。
    """
    span = _model_y_span(model)
    if span <= 0:
        if fallback:
            return fallback
        logger.warning("无法判定坐标单位 (跨度为 0), 按米处理")
        return 1.0
    err_m = abs(span - H_m) / max(H_m, 1e-6)
    err_mm = abs(span - H_m * 1000.0) / max(H_m * 1000.0, 1e-6)
    scale = 1000.0 if err_mm < err_m else 1.0
    logger.info("坐标单位判定: %s (y跨度=%.4f, 设计高度=%.3f m)",
                "毫米" if scale > 1 else "米", span, H_m)
    return scale


def _collect_labels(model) -> set:
    labels = set()
    for part in model.parts:
        try:
            labels.update(part.get_labels() or [])
        except Exception:
            pass
    return {str(x).lower() for x in labels}


def _label_faces_by_coords(model, H_m, R_m, r_gas_m, unit_scale=None) -> float:
    """按面片中心坐标为边界打标签 (进气/出气/进液/出液/壁面)。"""
    if unit_scale is None:
        unit_scale = _detect_unit_scale(model, H_m)

    H = H_m * unit_scale
    R = R_m * unit_scale
    r_gas = r_gas_m * unit_scale
    cut = CUT_DEPTH_M * unit_scale
    nozzle = NOZZLE_EXTRA_M * unit_scale
    tol = max(H * 0.01, 0.002 * unit_scale)

    boxes = _face_boxes(model)
    if not boxes:
        logger.warning("无 face zonelets, 无法打标签")
        return unit_scale

    buckets = {}
    for part, fz, bx in boxes:
        xmin, ymin, zmin, xmax, ymax, zmax = bx
        cx, cy, cz = (xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2
        flat_y = (ymax - ymin) < tol
        # 接管沿 X 或 Z 伸出, 端面在伸出方向上退化成一片
        flat_x = (xmax - xmin) < tol
        flat_z = (zmax - zmin) < tol
        r_axis = math.hypot(cx, cz)

        b = buckets.setdefault(part, {name: [] for name in EXPECTED_LABELS + ["wall"]})
        if flat_y and abs(cy) < tol and r_axis < R * 1.15:
            b["gasinlet"].append(fz)
        elif flat_y and cy > H + cut - tol and r_axis < R * 1.15:
            b["gasoutlet"].append(fz)
        elif ((flat_x and abs(cx) > R + nozzle * 0.5)
                or (flat_z and abs(cz) > R + nozzle * 0.5)):
            b["liquidinlet" if cy < H * 0.5 else "liquidoutlet"].append(fz)
        else:
            b["wall"].append(fz)

    for part, b in buckets.items():
        for name in EXPECTED_LABELS + ["wall"]:
            zonelets = b.get(name) or []
            if not zonelets:
                continue
            try:
                part.add_labels_on_zonelets([name], zonelets)
                logger.info("标签 %s: %d 面片 @%s", name, len(zonelets), part.name)
            except Exception as e:
                logger.warning("打标签失败 %s@%s: %s", name, part.name, e)
    return unit_scale


def _volume_mesh(mesh, model, prime) -> bool:
    """TET 优先 (省内存), 失败退 POLY; 成功后 delete_topology 暴露 cell zonelets。"""
    automesh = prime.AutoMesh(model)
    for name, fill in (("TET", prime.VolumeFillType.TET),
                       ("POLY", prime.VolumeFillType.POLY)):
        logger.info("尝试体网格填充: %s", name)
        ok, already = 0, 0
        for part in model.parts:
            params = prime.AutoMeshParams(model=model)
            params.volume_fill_type = fill
            try:
                automesh.mesh(part.id, automesh_params=params)
                ok += 1
            except Exception as e:
                if "Already volume meshed" in str(e):
                    already += 1
                else:
                    logger.warning("part '%s' %s 失败: %s", part.name, name, e)
        if ok or already:
            try:
                mesh.delete_topology(delete_edges=True)
            except Exception as e:
                logger.warning("delete_topology 跳过: %s", e)
            return True
    return False


def generate_mesh(
    reactor_height: float,
    reactor_diameter: float,
    gas_inlet_diameter: float,
    liquid_inlet_diameter: float,
    has_catalyst: bool = False,
    geometry_path=None,
    case_id: str = "manual",
    output_dir=None,
    mock: Optional[bool] = None,
) -> Dict:
    """
    生成 Fluent 网格。

    返回:
        dict: mesh_path / labels / sizing / mock 标记
    """
    out_dir = Path(output_dir) if output_dir else MESH_DIR
    ensure_dir(out_dir)
    cas_path = out_dir / f"mesh_{case_id}.cas.h5"
    msh_path = out_dir / f"mesh_{case_id}.msh.h5"

    H_m = float(reactor_height)
    R_m = float(reactor_diameter) / 2.0
    r_gas_m = float(gas_inlet_diameter) / 2.0
    sizing = plan_mesh_sizing(reactor_height, reactor_diameter,
                              gas_inlet_diameter, liquid_inlet_diameter)
    logger.info(
        "case %s 网格尺寸规划: 流体域体积=%.4f m³, 上限=%d 单元 -> "
        "max=%.4f m, min=%.4f m (预估≈%d 单元)",
        case_id, sizing["volume_m3"], sizing["cell_limit"],
        sizing["max_size"], sizing["min_size"], sizing["estimated_cells"])

    geometry_is_mock = _geometry_is_mock(geometry_path)
    try:
        from ansys.meshing import prime
        from ansys.meshing.prime import lucid
        from ansys.meshing.prime.autogen.fileiostructs import (
            CadReaderRoute, ExportFluentCaseParams,
            ExportFluentMeshingMeshParams, ImportCadParams, PartCreationType,
        )
        prime_available = True
    except Exception as e:
        logger.warning("未安装 ansys-meshing-prime (%s)", e)
        prime_available = False

    if mock is True or geometry_is_mock or not prime_available:
        logger.warning("case %s: 进入 mock 网格模式", case_id)
        return _mock_mesh(cas_path, sizing, case_id)

    client = None
    try:
        prime_root = os.path.join(
            os.environ.get("AWP_ROOT252", r"D:\Program Files\ANSYS Inc\v252"),
            "meshing", "Prime")
        # 固定 50055 会在上次崩溃残留进程上卡死; 每次换空闲端口。
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        prime_port = sock.getsockname()[1]
        sock.close()
        logger.info("启动 PyPrimeMesh (prime_root=%s, port=%s)",
                    prime_root, prime_port)
        client = prime.launch_prime(
            prime_root=prime_root, port=prime_port, timeout=120)
        model = client.model
        mesh = lucid.Mesh(model)

        # 一律优先 STEP: scdocx 在 Prime 里包围盒跨度常为 0, 网格会挂死。
        cad_path, route = _pick_cad(
            geometry_path, CadReaderRoute, prefer_native=False)
        logger.info("读入几何: %s", cad_path)
        cad_scale = cad_unit_scale(cad_path, H_m)
        # 一律按 MODEL 建 part: 催化剂床与主流区在 SCDM 已 ShareTopology,
        # 只有同属一个 part 才会共节点、界面才是 interior。若拆成两个 part,
        # 界面会变成两层 wall, 流体在床层上下不连通, 结果完全失真。
        creation = PartCreationType.MODEL

        base_min = sizing["min_size"]
        base_max = sizing["max_size"]
        cell_count = 0
        for remesh in range(MAX_REMESH_ROUNDS + 1):
            # 超标重划前必须清空 model, 否则旧网格残留会叠加
            if remesh > 0:
                _clear_model(model)
                mesh = lucid.Mesh(model)

            try:
                prime.FileIO(model).import_cad(cad_path, ImportCadParams(
                    model=model, cad_reader_route=route,
                    part_creation_type=creation, validate_shared_topology=True))
            except Exception as e:
                logger.warning("ImportCad 失败 (%s), 改用 lucid.read", e)
                mesh.read(cad_path)

            if not has_catalyst and len(model.parts) > 1:
                try:
                    mesh.merge_parts(parts_expression="*", new_name="reactor")
                except Exception as e:
                    logger.warning("merge_parts 跳过: %s", e)

            unit_scale = _detect_unit_scale(model, H_m, cad_scale)
            min_size = base_min * unit_scale
            max_size = base_max * unit_scale

            attempt = 0
            while True:
                try:
                    mesh.surface_mesh(min_size=float(min_size),
                                      max_size=float(max_size))
                    break
                except Exception as e:
                    # OOM 会连带打死 Prime 服务进程, gRPC 通道随之失效,
                    # 继续重试只是对着死连接空转, 直接抛出交由上层记录
                    if _is_oom(e):
                        logger.error(
                            "面网格内存溢出 (尺寸 min=%.4g max=%.4g, "
                            "单位系数=%.0f), 请检查坐标单位判定是否正确",
                            min_size, max_size, unit_scale)
                        raise
                    attempt += 1
                    if attempt > 3:
                        logger.error("面网格连续失败, 放弃: %s", e)
                        raise
                    max_size *= 1.5
                    min_size = max(min_size * 1.5, MIN_FACE_SIZE_M * unit_scale)
                    logger.warning("面网格失败 (%s), 第 %d 次放粗重试", e, attempt)

            unit_scale = _detect_unit_scale(model, H_m, cad_scale)
            _label_faces_by_coords(model, H_m, R_m, r_gas_m, unit_scale)

            mesh.compute_volumes(create_zones_per_volume=True)
            if not _volume_mesh(mesh, model, prime):
                raise RuntimeError(
                    "体网格生成失败。催化剂案例请勿合并多体, "
                    "并确认 SCDM 已 ShareTopology。")

            cell_count = _count_cells(model)
            logger.info("case %s: 第 %d 轮体网格单元数 = %d (上限 %d)",
                        case_id, remesh + 1, cell_count, sizing["cell_limit"])
            if cell_count <= sizing["cell_limit"] or cell_count == 0:
                break
            if remesh == MAX_REMESH_ROUNDS:
                logger.warning("case %s: 放粗 %d 次后仍为 %d 单元, 按现状导出",
                               case_id, MAX_REMESH_ROUNDS, cell_count)
                break
            # 按实测/上限的立方根放粗, 一次到位而非盲目乘系数
            factor = (cell_count / float(sizing["cell_limit"])) ** (1.0 / 3.0)
            factor = max(factor * 1.05, 1.1)
            base_max *= factor
            base_min = min(base_min * factor, base_max)
            logger.warning("case %s: 单元数超限, 尺寸放粗 %.2f 倍后重划 "
                           "(max=%.4f m)", case_id, factor, base_max)

        sizing["actual_cells"] = cell_count

        # delete_topology 清掉了标签, 建 Zone 前必须重打
        unit_scale = _detect_unit_scale(model, H_m, cad_scale)
        _label_faces_by_coords(model, H_m, R_m, r_gas_m, unit_scale)
        labels = _collect_labels(model)
        missing = set(EXPECTED_LABELS) - labels
        if missing:
            logger.warning("边界标签仍缺 %s, Fluent 侧将按坐标重命名兜底", missing)
        try:
            mesh.create_zones_from_labels()
        except Exception as e:
            logger.warning("create_zones_from_labels 警告: %s", e)

        file_io = prime.FileIO(model)
        out_path = None
        try:
            file_io.export_fluent_case(
                str(cas_path), ExportFluentCaseParams(model=model, cff_format=True))
            if cas_path.exists() and cas_path.stat().st_size > 10000:
                out_path = cas_path
        except Exception as e:
            logger.warning("cas.h5 导出失败: %s", e)
        if out_path is None:
            try:
                file_io.export_fluent_meshing_mesh(
                    str(msh_path),
                    ExportFluentMeshingMeshParams(model=model, cff_format=True))
                if msh_path.exists():
                    out_path = msh_path
            except Exception as e:
                logger.warning("msh.h5 导出失败: %s", e)
        if out_path is None:
            raise RuntimeError("网格导出失败 (cas.h5 与 msh.h5 均不可用)")

        logger.info("case %s: 网格完成 -> %s", case_id, out_path)
        return {"mesh_path": str(out_path), "labels": sorted(labels),
                "sizing": sizing, "unit_scale": unit_scale, "mock": False}
    finally:
        if client is not None:
            try:
                client.exit()
            except Exception as e:
                logger.warning("关闭 Prime 客户端出错: %s", e)


def _count_cells(model) -> int:
    """统计模型体网格单元总数; 取不到时返回 0 (视为未知, 不触发放粗)。"""
    total = 0
    try:
        from ansys.meshing import prime
        params = prime.PartSummaryParams(model=model)
        for part in model.parts:
            summary = part.get_summary(params)
            total += int(getattr(summary, "n_cells", 0) or 0)
    except Exception as e:
        logger.warning("单元数统计失败 (%s), 跳过超限校验", e)
        return 0
    return total


def _clear_model(model) -> None:
    """删除模型内全部 part, 为重划网格准备干净环境。"""
    try:
        ids = [p.id for p in model.parts]
        if ids:
            model.delete_parts(ids)
    except Exception as e:
        logger.warning("清空 model 失败: %s", e)


def _pick_cad(geometry_path, cad_reader_route, prefer_native: bool = False):
    """
    选择几何文件与读取通道。

    切分床层时必须读 scdocx (带 ShareTopology), 否则界面在网格中断开。
    空塔仍优先 STEP, 与已有毫米量纲网格流程兼容。单位由 cad_unit_scale
    / _detect_unit_scale 判定, Fluent 按返回的 unit_scale 决定是否缩放到米。
    """
    if geometry_path is None:
        raise FileNotFoundError("未提供几何文件路径")
    base = Path(geometry_path)
    stem_dir, stem = base.parent, base.stem
    order = ((".scdocx", cad_reader_route.SPACECLAIM),
             (".stp", cad_reader_route.PROGRAMCONTROLLED))
    if not prefer_native:
        order = (order[1], order[0])
    for suffix, route in order:
        cand = stem_dir / f"{stem}{suffix}"
        if cand.exists():
            return str(cand), route
    if base.exists():
        return str(base), cad_reader_route.PROGRAMCONTROLLED
    raise FileNotFoundError(f"未找到几何文件: {geometry_path}")


def _geometry_is_mock(geometry_path) -> bool:
    """占位几何 (mock STEP) 无法真实划网格, 提前识别。"""
    if not geometry_path:
        return True
    p = Path(geometry_path)
    if not p.exists():
        return True
    try:
        return p.read_text(encoding="utf-8", errors="ignore")[:64].startswith("MOCK")
    except Exception:
        return False


def _mock_mesh(cas_path: Path, sizing: Dict, case_id: str) -> Dict:
    """离线占位网格: 写出尺寸规划摘要, 供批处理流程校验。"""
    ensure_dir(cas_path)
    text = ["MOCK MESH (PyPrimeMesh unavailable or geometry is mock)",
            f"case_id = {case_id}"]
    text += [f"{k} = {v}" for k, v in sizing.items()]
    text.append("labels = " + ", ".join(EXPECTED_LABELS))
    cas_path.write_text("\n".join(text) + "\n", encoding="utf-8")
    return {"mesh_path": str(cas_path), "labels": list(EXPECTED_LABELS),
            "sizing": sizing, "unit_scale": 1000.0, "mock": True}


if __name__ == "__main__":
    from common.paths import add_src_to_syspath, ensure_project_dirs
    add_src_to_syspath()
    ensure_project_dirs()
    import pandas as pd

    from common.paths import DATABASE_DIR
    doe = pd.read_csv(DATABASE_DIR / "doe_cases.csv")
    for _, r in doe.iterrows():
        s = plan_mesh_sizing(r["reactor_height"], r["reactor_diameter"],
                             r["gas_inlet_diameter"], r["liquid_inlet_diameter"])
        logger.info("%s: V=%.3f m³ max=%.1f mm min=%.1f mm 预估=%d",
                    r["case_id"], s["volume_m3"], s["max_size"] * 1000,
                    s["min_size"] * 1000, s["estimated_cells"])
