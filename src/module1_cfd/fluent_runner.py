# -*- coding: utf-8 -*-
"""
模块1 流体求解接口 (fluent_runner.py)

职责:
    对外只暴露 run_fluent(...), 返回宏观流场特征: 停留时间分布 (RTD)、
    等效串联釜数 N、水力停留时间 HRT、系统压降、气相持液/持气率。
    这些量是模块3 CRN 解耦计算的输入 (N-CSTR 模型的 N 与 HRT)。

两种执行路径:
    1. 真实路径: 检测到 ansys-fluent-core 且给了可用网格时, 走 PyFluent
       (Eulerian 双相 + k-epsilon 稳态), 从进出口面积分反算压降。
    2. Mock 路径 (默认): 用经验关联式给出物理上自洽的 RTD 与压降。
       批量造数据阶段先用 Mock 打通全链路, 再逐案替换为真实求解结果。

Mock 的物理依据 (不是随机数):
    - 串联釜数 N 由高径比与催化剂床层推得: 细长塔 + 固定床更接近平推流 (N 大),
      强鼓泡会加剧返混 (N 小)。
    - RTD 采用 tanks-in-series 解析式 E(t)=N^N t^(N-1)/((N-1)! τ^N) exp(-Nt/τ)。
    - 压降 = 静液柱 + 布气板局部损失 + 催化剂床 Ergun 阻力。
"""

import csv
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import FLUENT_RESULTS_DIR, ensure_dir, get_logger

logger = get_logger("fluent_runner")

# ---- 物性与经验常数 ----
RHO_LIQUID = 998.2        # kg/m³ 水密度
RHO_GAS = 1.29            # kg/m³ 含氧气体密度
G = 9.81                  # m/s²
MU_LIQUID = 1.0e-3        # Pa·s 水动力粘度
DISTRIBUTOR_K = 2.5       # 布气板局部阻力系数
BED_POROSITY = 0.45       # 催化剂床空隙率 (球形颗粒堆积典型值)
PARTICLE_DIAMETER = 0.003  # m 催化剂颗粒当量直径
RTD_POINTS = 60           # RTD 曲线采样点数


def _log_gamma(x: float) -> float:
    """lgamma 包装, 供 RTD 解析式在 N 较大时避免阶乘溢出。"""
    return math.lgamma(x)


def estimate_n_cstr(reactor_height: float, reactor_diameter: float,
                    superficial_gas_velocity: float,
                    has_catalyst: bool, catalyst_bed_height: float) -> float:
    """
    估算等效串联全混釜数 N (返混程度的度量)。

    N -> 1 表示全混, N -> 大 表示平推流。这里的关联式反映三个工程事实:
        - 高径比越大, 轴向返混相对越弱;
        - 催化剂固定床起整流作用, 显著抬高 N;
        - 表观气速越高, 鼓泡搅动越剧烈, 返混越强。
    """
    aspect = reactor_height / max(reactor_diameter, 1e-6)
    n = 1.0 + 0.55 * (aspect ** 0.85)
    if has_catalyst and catalyst_bed_height > 0:
        bed_fraction = min(catalyst_bed_height / reactor_height, 1.0)
        n *= (1.0 + 1.2 * bed_fraction)
    # 气速抑制项: 0.02 m/s 量级的表观气速已属较强鼓泡
    n /= (1.0 + 8.0 * max(superficial_gas_velocity, 0.0))
    return max(1.0, round(n, 2))


def tanks_in_series_rtd(tau_s: float, n_cstr: float,
                        n_points: int = RTD_POINTS) -> List[Dict]:
    """
    tanks-in-series 模型的 RTD 曲线。

    E(t) = N^N * t^(N-1) / ((N-1)! * τ^N) * exp(-N t / τ)
    以对数 Gamma 计算避免 N 较大时阶乘溢出; 返回 [{t_s, E, F}] (F 为累积分布)。
    """
    n = max(n_cstr, 1.0)
    tau = max(tau_s, 1e-6)
    t_max = 3.0 * tau
    dt = t_max / n_points
    curve, cumulative = [], 0.0
    for i in range(1, n_points + 1):
        t = i * dt
        log_e = (n * math.log(n) + (n - 1.0) * math.log(t)
                 - _log_gamma(n) - n * math.log(tau) - n * t / tau)
        e = math.exp(log_e)
        cumulative += e * dt
        curve.append({"t_s": round(t, 3), "E": e, "F": min(cumulative, 1.0)})
    return curve


def estimate_pressure_drop(reactor_height: float, reactor_diameter: float,
                           liquid_flow_m3h: float, gas_flow_m3h: float,
                           has_catalyst: bool, catalyst_bed_height: float) -> Dict:
    """
    系统压降分解: 静液柱 + 布气板局部损失 + 催化剂床 Ergun 阻力。

    返回各分项与合计 (Pa), 供报告核算风机/水泵扬程。
    """
    area = math.pi * (reactor_diameter / 2.0) ** 2
    u_liquid = (liquid_flow_m3h / 3600.0) / max(area, 1e-9)
    u_gas = (gas_flow_m3h / 3600.0) / max(area, 1e-9)

    hydrostatic = RHO_LIQUID * G * reactor_height
    distributor = 0.5 * RHO_GAS * DISTRIBUTOR_K * u_gas ** 2 * 1.0e3

    bed = 0.0
    if has_catalyst and catalyst_bed_height > 0:
        eps = BED_POROSITY
        dp = PARTICLE_DIAMETER
        viscous = 150.0 * MU_LIQUID * (1 - eps) ** 2 * u_liquid / (eps ** 3 * dp ** 2)
        inertial = 1.75 * RHO_LIQUID * (1 - eps) * u_liquid ** 2 / (eps ** 3 * dp)
        bed = (viscous + inertial) * catalyst_bed_height

    total = hydrostatic + distributor + bed
    return {
        "hydrostatic_pa": round(hydrostatic, 1),
        "distributor_pa": round(distributor, 1),
        "catalyst_bed_pa": round(bed, 1),
        "total_pa": round(total, 1),
        "superficial_liquid_velocity": round(u_liquid, 6),
        "superficial_gas_velocity": round(u_gas, 6),
    }


def ergun_resistances(porosity: float = BED_POROSITY,
                      particle_diameter: float = PARTICLE_DIAMETER) -> Dict:
    """
    球形填料 Ergun 式换成 Fluent 多孔介质系数。

    粘性阻力 1/α = 150 (1-ε)² / (ε³ dp²)   [1/m²]
    惯性阻力 C2 = 3.5 (1-ε) / (ε³ dp)      [1/m]
    Fluent 会再乘 μ 与 ½ρ|v|, 所以这里不能再乘粘度或密度。
    """
    eps = max(min(float(porosity), 0.95), 0.05)
    dp = max(float(particle_diameter), 1e-6)
    viscous = 150.0 * (1.0 - eps) ** 2 / (eps ** 3 * dp ** 2)
    inertial = 3.5 * (1.0 - eps) / (eps ** 3 * dp)
    return {
        "porosity": eps,
        "viscous_m2": viscous,
        "inertial_m": inertial,
        "particle_diameter": dp,
    }


def estimate_gas_holdup(superficial_gas_velocity: float) -> float:
    """
    气相持气率经验式 (鼓泡塔均匀鼓泡区): ε_g ≈ 0.6 * u_g^0.7。
    微纳米气泡体系持气率偏高, 这里取常见文献量级上限附近。
    """
    return round(min(0.6 * max(superficial_gas_velocity, 0.0) ** 0.7, 0.35), 4)


def run_fluent(
    reactor_height: float,
    reactor_diameter: float,
    liquid_flow_m3h: float,
    gas_flow_m3h: float,
    has_catalyst: bool = False,
    catalyst_bed_height: float = 0.0,
    effective_volume_m3: Optional[float] = None,
    gas_inlet_diameter: Optional[float] = None,
    liquid_inlet_diameter: Optional[float] = None,
    mesh_path=None,
    mesh_unit_scale: float = 1000.0,
    case_id: str = "manual",
    output_dir=None,
    mock: Optional[bool] = None,
) -> Dict:
    """
    提交流体求解并返回宏观流场特征。

    参数:
        liquid_flow_m3h / gas_flow_m3h  进液/进气体积流量 (m³/h)
        effective_volume_m3             有效液相容积, 缺省按塔体几何计算
        mesh_path                       网格文件; mock 网格会自动转 Mock 求解
        mock                            None=自动, True/False 强制

    返回:
        dict: hrt_s / n_cstr / rtd (曲线) / pressure_drop / gas_holdup / rtd_csv
    """
    out_dir = Path(output_dir) if output_dir else FLUENT_RESULTS_DIR
    ensure_dir(out_dir)

    volume = _effective_liquid_volume(
        reactor_height, reactor_diameter, has_catalyst, catalyst_bed_height,
        override=effective_volume_m3)
    q_liquid_m3s = max(liquid_flow_m3h / 3600.0, 1e-12)
    hrt_s = volume / q_liquid_m3s
    rtd_source = "empirical"

    # 进气口为塔底整面, 截面积按塔径计算 (与几何一致)
    d_gas = float(reactor_diameter)
    d_liq = float(liquid_inlet_diameter or (0.1 * reactor_diameter))
    a_gas = math.pi * (d_gas / 2.0) ** 2
    a_liq = math.pi * (d_liq / 2.0) ** 2
    v_liquid = (liquid_flow_m3h / 3600.0) / max(a_liq, 1e-9)
    v_gas = (gas_flow_m3h / 3600.0) / max(a_gas, 1e-9)

    pressure = estimate_pressure_drop(
        reactor_height, reactor_diameter, liquid_flow_m3h, gas_flow_m3h,
        has_catalyst, catalyst_bed_height)
    u_gas = pressure["superficial_gas_velocity"]
    n_cstr = estimate_n_cstr(reactor_height, reactor_diameter, u_gas,
                             has_catalyst, catalyst_bed_height)

    case_file = ""
    real = None
    use_mock = mock is True or (mock is None and not _fluent_available(mesh_path))
    if use_mock:
        logger.info("case %s: Mock 求解 (HRT=%.1f s, N=%.2f, ΔP=%.0f Pa)",
                    case_id, hrt_s, n_cstr, pressure["total_pa"])
    else:
        real = _try_real_fluent(
            mesh_path=mesh_path, case_id=case_id, out_dir=out_dir,
            v_liquid=v_liquid, v_gas=v_gas, has_catalyst=has_catalyst,
            reactor_height=reactor_height,
            catalyst_bed_height=catalyst_bed_height,
            mesh_unit_scale=mesh_unit_scale,
            tau_s=hrt_s)
        if real:
            # 进出口表压不含静液柱。总压降 = 经验静液柱 + 布气 + 床层,
            # Fluent 边界压差只记为摩擦分项。
            dp_flow = real.get("pressure_drop_pa")
            if dp_flow is not None:
                pressure["flow_pa"] = round(float(dp_flow), 2)
                pressure["source"] = "empirical_hydro+fluent_friction"
            else:
                pressure["flow_pa"] = None
                pressure["source"] = "empirical"
            if real.get("hrt_s"):
                hrt_s = float(real["hrt_s"])
                rtd_source = "fluent_tracer"
            if real.get("n_cstr"):
                n_cstr = float(real["n_cstr"])
                rtd_source = "fluent_tracer"
            case_file = real.get("case_file", "")
            logger.info("case %s: PyFluent 求解完成, 摩擦=%s Pa, 总压降=%.0f Pa, "
                        "HRT=%.1f s, N=%.2f, RTD=%s",
                        case_id, pressure.get("flow_pa"), pressure["total_pa"],
                        hrt_s, n_cstr, rtd_source)
        else:
            logger.warning("case %s: PyFluent 求解未成功, 回退 Mock 结果", case_id)
            use_mock = True

    tracer_rtd = real.get("rtd") if (not use_mock and real) else None
    rtd = tracer_rtd or tanks_in_series_rtd(hrt_s, n_cstr)
    rtd_csv = out_dir / f"rtd_{case_id}.csv"
    with open(rtd_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["t_s", "E", "F"])
        writer.writeheader()
        writer.writerows(rtd)

    # RTD 一阶矩 (平均停留时间): 与理论 τ 对比可校核曲线是否自洽
    dt = rtd[0]["t_s"] if rtd else 0.0
    mean_t = sum(p["t_s"] * p["E"] for p in rtd) * dt
    return {
        "case_id": case_id,
        "hrt_s": round(hrt_s, 2),
        "hrt_min": round(hrt_s / 60.0, 3),
        "n_cstr": n_cstr,
        "effective_volume_m3": round(volume, 4),
        "gas_holdup": estimate_gas_holdup(u_gas),
        "pressure_drop_pa": pressure["total_pa"],
        "pressure_breakdown": pressure,
        "rtd_mean_t_s": round(mean_t, 2),
        "rtd_variance_s2": round(hrt_s ** 2 / max(n_cstr, 1e-6), 2),
        "rtd_csv": str(rtd_csv),
        "rtd": rtd,
        "rtd_source": rtd_source,
        "case_file": case_file,
        "velocity_liquid": round(v_liquid, 6),
        "velocity_gas": round(v_gas, 6),
        "mock": use_mock,
    }


def _fluent_available(mesh_path) -> bool:
    """真实求解需同时满足: 装了 ansys-fluent-core 且网格不是占位文件。"""
    try:
        import ansys.fluent.core  # noqa: F401
    except Exception:
        return False
    if not mesh_path:
        return False
    p = Path(mesh_path)
    if not p.exists():
        return False
    try:
        return not p.read_text(encoding="utf-8", errors="ignore")[:64].startswith("MOCK")
    except Exception:
        return True


INLET_ZONES = ("liquidinlet", "gasinlet")
OUTLET_ZONES = ("liquidoutlet", "gasoutlet")
FLUENT_ITERATIONS = 600  # Eulerian 双相比单相难收敛, 适当加长
ENABLE_UDS_TRACER = False  # 示踪未稳定, 批处理关闭, HRT/N 用公式
# hidden_gui 仍开 OpenGL, 残差默认灌进 Cursor 终端, 上次因此卡死。
# no_gui_or_graphics = Fluent -g; 关 transcript 后残差只留在 Fluent 侧。
FLUENT_UI_MODE = os.environ.get("FLUENT_UI_MODE", "no_gui_or_graphics")


def _fluent_processor_count() -> int:
    try:
        return max(1, int(os.environ.get("FLUENT_PROCESSOR_COUNT", "2")))
    except ValueError:
        return 2


def launch_solver_session():
    """启动无界面 Fluent, 不向 Python/Cursor 转发求解 transcript。"""
    import ansys.fluent.core as pyfluent
    try:
        pyfluent.set_log_level("ERROR")
    except Exception:
        pass
    kwargs = dict(
        product_version="25.2.0",
        mode="solver",
        dimension=3,
        precision="double",
        processor_count=_fluent_processor_count(),
        ui_mode=FLUENT_UI_MODE,
        graphics_driver="null",
        start_transcript=False,
        cleanup_on_exit=True,
    )
    try:
        return pyfluent.launch_fluent(**kwargs)
    except TypeError:
        kwargs.pop("graphics_driver", None)
        try:
            return pyfluent.launch_fluent(**kwargs)
        except TypeError:
            kwargs.pop("start_transcript", None)
            return pyfluent.launch_fluent(**kwargs)
RTD_TRACE_STEPS = 120    # 液相示踪步数, 覆盖约 3τ
RTD_TRACE_TAU_SPAN = 3.0
RTD_ITERS_PER_STEP = 6


def _effective_liquid_volume(reactor_height: float, reactor_diameter: float,
                             has_catalyst: bool, catalyst_bed_height: float,
                             override=None) -> float:
    """液相容积。有床层时扣掉固体所占 (1-ε)V_bed。"""
    if override is not None:
        return max(float(override), 1e-9)
    area = math.pi * (reactor_diameter / 2.0) ** 2
    vol = area * reactor_height
    if has_catalyst and catalyst_bed_height > 0:
        bed = min(float(catalyst_bed_height), float(reactor_height))
        vol -= area * bed * (1.0 - BED_POROSITY)
    return max(vol, 1e-9)


def _exec_tui(solver, command: str) -> bool:
    """执行一条 TUI。scheme 通道最稳, settings.execute_tui 作兜底。"""
    cmd = command.strip()
    if not cmd.startswith("/"):
        cmd = "/" + cmd
    try:
        solver.scheme.exec(("(ti-menu-load-string %s)" % repr(cmd),))
        return True
    except Exception:
        pass
    try:
        solver.settings.execute_tui(cmd)
        return True
    except Exception:
        pass
    return False


def _tui_quote(name: str) -> str:
    """区名含冒号/空格时必须加引号, 否则 TUI 会 eof inside list。"""
    s = str(name).strip()
    if not s or s[0] in "\"'":
        return s
    if any(c in s for c in (":", " ", "/", "\\")):
        return '"%s"' % s
    return s


def _rename_mesh_zone(solver, old: str, new: str) -> bool:
    if not old or old == new:
        return True
    try:
        solver.settings.mesh.modify_zones.zone_name(
            zone_name=old, new_name=new)
        return True
    except Exception:
        pass
    return _exec_tui(
        solver,
        "mesh/modify-zones/zone-name %s %s" % (_tui_quote(old), _tui_quote(new)))


def _set_gravity(solver, case_id: str) -> None:
    """重力沿 -Y, 操作密度取 0, 避免 Fluent 把静液柱减掉。"""
    applied = False
    try:
        g = solver.settings.setup.general.operating_conditions.gravity
        g.enable = True
        try:
            g.components = [0.0, -G, 0.0]
        except Exception:
            g.y_component = -G
        applied = True
    except Exception as e:
        logger.debug("case %s: gravity settings API 失败: %s", case_id, e)
    if not applied:
        applied = _exec_tui(solver, "define/operating-conditions/gravity yes 0 -9.81 0")
    _exec_tui(solver, "define/operating-conditions/operating-density yes 0")
    if applied:
        logger.info("case %s: 重力 = (0, %.2f, 0)", case_id, -G)
    else:
        logger.warning("case %s: 重力设置失败", case_id)


def _copy_materials(solver, case_id: str) -> None:
    for name in ("water-liquid", "air"):
        ok = False
        try:
            solver.settings.setup.materials.database.copy_by_name(
                type="fluid", name=name)
            ok = True
        except Exception:
            ok = _exec_tui(solver, "define/materials/copy fluid %s" % name)
        if ok:
            logger.info("case %s: 材料库拷入 %s", case_id, name)
        else:
            logger.warning("case %s: 拷贝材料 %s 失败", case_id, name)


def _enable_eulerian(solver, case_id: str) -> bool:
    """打开 Eulerian, 主相水、次相空气。"""
    ok = False
    try:
        solver.settings.setup.models.multiphase.model = "eulerian"
        ok = True
    except Exception:
        ok = _exec_tui(solver, "define/models/multiphase/model eulerian")
    if not ok:
        logger.warning("case %s: 无法打开 Eulerian", case_id)
        return False
    _exec_tui(
        solver,
        "define/phases/set-domain-properties/change-phases-names water-liquid air")
    _exec_tui(
        solver,
        "define/phases/set-domain-properties/phase-1/material water-liquid")
    _exec_tui(
        solver,
        "define/phases/set-domain-properties/phase-2/material air")
    logger.info("case %s: Eulerian 双相 (water-liquid + air)", case_id)
    return True


def _fluid_zone_names(solver) -> List[str]:
    try:
        return list(solver.settings.setup.cell_zone_conditions.fluid.keys())
    except Exception:
        return []


def _set_zone_material_water(solver, zone: str) -> None:
    _exec_tui(solver, "define/boundary-conditions/fluid %s yes water-liquid" % zone)
    try:
        cz = solver.settings.setup.cell_zone_conditions.fluid[zone]
        if hasattr(cz, "material"):
            cz.material = "water-liquid"
        general = getattr(cz, "general", None)
        if general is not None and hasattr(general, "material"):
            general.material = "water-liquid"
    except Exception:
        pass


def _apply_porous(solver, zone: str, case_id: str) -> bool:
    """
    Eulerian 下多孔开关/孔隙率写在 mixture, 阻力系数写在各相。
    官方 settings 字段是 porous_zone, 不是 porous.enable。
    """
    coeffs = ergun_resistances()
    visc = [coeffs["viscous_m2"]] * 3
    iner = [coeffs["inertial_m"]] * 3
    payload = {
        "porous": True,
        "porosity": coeffs["porosity"],
        "viscous_resistance": visc,
        "inertial_resistance": iner,
        "rel_vel_resistance": True,
        "direction_1_vector": [0, 1, 0],
        "direction_2_vector": [1, 0, 0],
    }
    applied = False
    try:
        cz = solver.settings.setup.cell_zone_conditions.fluid[zone]
    except Exception as e:
        logger.debug("case %s: 读不到 zone %s: %s", case_id, zone, e)
        cz = None

    if cz is not None:
        targets = [cz]
        for getter in (
            lambda: cz.phase["mixture"] if hasattr(cz, "phase") else None,
            lambda: cz.mixture if hasattr(cz, "mixture") else None,
        ):
            try:
                obj = getter()
                if obj is not None:
                    targets.append(obj)
            except Exception:
                pass
        for target in targets:
            try:
                if hasattr(target, "porous_zone"):
                    target.porous_zone = payload
                    applied = True
                    break
            except Exception as e:
                logger.debug("case %s: porous_zone 写入失败: %s", case_id, e)
            try:
                pz = getattr(target, "porous_zone", None) or getattr(target, "porous", None)
                if pz is None:
                    continue
                if hasattr(pz, "porous"):
                    pz.porous = True
                elif hasattr(pz, "enable"):
                    pz.enable = True
                if hasattr(pz, "porosity"):
                    try:
                        pz.porosity = coeffs["porosity"]
                    except Exception:
                        pz.porosity.value = coeffs["porosity"]
                for attr, val in (("viscous_resistance", visc),
                                  ("inertial_resistance", iner)):
                    if hasattr(pz, attr):
                        setattr(pz, attr, val)
                applied = True
                break
            except Exception as e:
                logger.debug("case %s: 多孔对象写入失败: %s", case_id, e)

    if not applied:
        # Eulerian: 先选 mixture, 再开多孔
        applied = _exec_tui(
            solver,
            "define/boundary-conditions/fluid %s mixture no no no no no yes "
            "yes no %s no %s no %s no %s no %s no %s no %s"
            % (_tui_quote(zone), coeffs["porosity"],
               coeffs["viscous_m2"], coeffs["viscous_m2"],
               coeffs["viscous_m2"],
               coeffs["inertial_m"], coeffs["inertial_m"],
               coeffs["inertial_m"]))
    if applied:
        logger.info("case %s: %s 多孔 ε=%.2f 粘性=%.3e 惯性=%.3e",
                    case_id, zone, coeffs["porosity"],
                    coeffs["viscous_m2"], coeffs["inertial_m"])
    else:
        logger.warning("case %s: %s 多孔介质设置失败", case_id, zone)
    return applied


def _pick_parent_fluid(names) -> Optional[str]:
    for n in names:
        if "catalyst" not in n.lower():
            return n
    return next(iter(names), None)


def _mark_bed_cells(solver, y_lo: float, y_hi: float, case_id: str) -> Optional[str]:
    """用 hexa / 字段区间把 (H-bed, H) 打成 bed_mark。"""
    name = "bed_mark"
    payloads = [
        {
            "type": {
                "option": "hexahedron",
                "hexahedron": {
                    "inside": True,
                    "min_point": [-50.0, float(y_lo), -50.0],
                    "max_point": [50.0, float(y_hi), 50.0],
                },
            }
        },
        {
            "type": {
                "option": "field-value",
                "field_value": {
                    "field": "y-coordinate",
                    "option": {
                        "option": "inside-range",
                        "inside_range": [float(y_lo), float(y_hi)],
                    },
                },
            }
        },
    ]
    for getter in (
        lambda: solver.settings.solution.cell_registers,
        lambda: solver.settings.mesh.adapt.cell_registers,
    ):
        try:
            regs = getter()
        except Exception:
            regs = None
        if regs is None:
            continue
        try:
            regs.create(name=name)
        except Exception:
            pass
        for payload in payloads:
            try:
                regs[name] = payload
                logger.info("case %s: 床层 register=%s (Y=%.3f~%.3f)",
                            case_id, name, y_lo, y_hi)
                return name
            except Exception:
                try:
                    regs[name].type = payload["type"]
                    logger.info("case %s: 床层 register=%s (Y=%.3f~%.3f)",
                                case_id, name, y_lo, y_hi)
                    return name
                except Exception as e:
                    logger.debug("case %s: register 写入失败: %s", case_id, e)

    tui_cmds = [
        "mesh/adapt/cell-registers/add %s hexahedron yes -50 %s -50 50 %s 50"
        % (name, y_lo, y_hi),
        "adapt/mark-inout-iso-range y-coordinate no %s %s" % (y_lo, y_hi),
        "adapt/mark/iso-value y-coordinate %s %s" % (y_lo, y_hi),
    ]
    for cmd in tui_cmds:
        if _exec_tui(solver, cmd):
            logger.info("case %s: TUI 打标 %s", case_id, cmd)
            return name
    return None


def _sep_marked_zone(solver, parent: str, register: str) -> None:
    """按 register 把 parent 拆出新 cell zone。TUI 补全 yes 确认。"""
    quoted_p = _tui_quote(parent)
    quoted_r = _tui_quote(register)
    try:
        solver.tui.mesh.modify_zones.sep_cell_zone_mark(parent, register, "yes")
        return
    except Exception:
        pass
    cmds = [
        "mesh/modify-zones/sep-cell-zone-mark %s %s yes" % (quoted_p, quoted_r),
        'mesh/modify-zones/sep-cell-zone-mark %s ""%s"" yes' % (quoted_p, register),
        "mesh/modify-zones/sep-cell-zone-mark %s %s yes c activate-all"
        % (quoted_p, quoted_r),
        "mesh/modify-zones/sep-cell-zone-mark %s 0 yes" % quoted_p,
    ]
    for cmd in cmds:
        _exec_tui(solver, cmd)


def _separate_bed_zone(solver, reactor_height: float, bed_height: float,
                       case_id: str) -> Optional[str]:
    """
    须在打开 Eulerian 之前调用。
    几何不切开。按 Y 把床层段单元从 fluid 中分离成名为 catalyst 的 cell zone。
    区间: (H - 床层高) < Y < H, 不含顶部 5 cm 出气凸台。
    """
    if bed_height <= 0:
        return None
    y_lo = float(reactor_height) - float(bed_height)
    y_hi = float(reactor_height)
    names = _fluid_zone_names(solver)
    parent = _pick_parent_fluid(names)
    if not parent:
        logger.warning("case %s: 无流体 zone, 无法分离床层", case_id)
        return None

    # 冒号区名先改成 fluid, 后续 TUI 才稳
    if parent != "fluid":
        if _rename_mesh_zone(solver, parent, "fluid"):
            logger.info("case %s: 流体区 %s 改名为 fluid", case_id, parent)
            parent = "fluid"
        else:
            logger.warning("case %s: 流体区改名失败, 继续用 %s", case_id, parent)

    before = set(_fluid_zone_names(solver))
    named = [n for n in before if "catalyst" in n.lower()]
    if named:
        logger.info("case %s: 已有床层 zone %s", case_id, named)
        return named[0]

    register = _mark_bed_cells(solver, y_lo, y_hi, case_id)
    if register:
        _sep_marked_zone(solver, parent, register)
    after = set(_fluid_zone_names(solver))
    new_zones = [n for n in after if n not in before]
    named = [n for n in after if "catalyst" in n.lower()]
    if named:
        logger.info("case %s: 床层单元已分离为 %s (Y=%.3f~%.3f)",
                    case_id, named, y_lo, y_hi)
        return named[0]
    if new_zones:
        src = new_zones[0]
        if _rename_mesh_zone(solver, src, "catalyst"):
            logger.info("case %s: 床层单元分离为 %s, 已改名 catalyst",
                        case_id, src)
            return "catalyst"
        logger.info("case %s: 床层单元分离为 %s", case_id, src)
        return src
    logger.warning("case %s: 按 Y 分离床层失败, 现有 zone=%s",
                   case_id, _fluid_zone_names(solver))
    return None


def _apply_cell_zones(solver, has_catalyst: bool, case_id: str) -> None:
    """
    所有流体区材料设为水。只在已分离出的 catalyst zone 上加多孔。
    绝不把整塔当成填料。
    """
    names = _fluid_zone_names(solver)
    if not names:
        logger.warning("case %s: 未找到流体 cell zone", case_id)
        return
    for name in names:
        _set_zone_material_water(solver, name)

    if not has_catalyst:
        logger.info("case %s: 空塔, 不开多孔。fluid zone=%s", case_id, names)
        return

    catalyst_zones = [n for n in names if "catalyst" in n.lower()]
    if not catalyst_zones:
        logger.warning("case %s: 未分离出床层 zone, 跳过多孔 (避免整塔填阻)。"
                       "现有 zone=%s", case_id, names)
        return
    for zone in catalyst_zones:
        _apply_porous(solver, zone, case_id)


def _set_phase_volume_fraction(solver, zone: str, air_vf: float,
                               case_id: str) -> None:
    """进口次相 (air) 体积分数。"""
    bc = solver.settings.setup.boundary_conditions
    set_ok = False
    try:
        inlet = bc.velocity_inlet[zone]
        for path in (
            lambda: setattr(inlet.multiphase.volume_fraction["air"],
                            "value", air_vf),
            lambda: setattr(inlet.phase["air"].multiphase.volume_fraction,
                            "value", air_vf),
            lambda: setattr(inlet.phase["phase-2"].multiphase.volume_fraction,
                            "value", air_vf),
        ):
            try:
                path()
                set_ok = True
                break
            except Exception:
                continue
    except Exception:
        pass
    if not set_ok:
        # 次相体积分数: 先试 air 再试 phase-2
        set_ok = (
            _exec_tui(solver,
                      "define/boundary-conditions/velocity-inlet %s air "
                      "yes yes no no no no no yes %s" % (zone, air_vf))
            or _exec_tui(solver,
                         "define/boundary-conditions/velocity-inlet %s "
                         "phase-2 yes yes no no no no no yes %s"
                         % (zone, air_vf)))
    logger.info("case %s: %s 空气体积分数 = %.2f (%s)",
                case_id, zone, air_vf, "ok" if set_ok else "未写入, 用默认")


def _reapply_zone_types(solver, zones: Dict[str, List[str]],
                        case_id: str) -> None:
    bc = solver.settings.setup.boundary_conditions
    for key, names in zones.items():
        if key in INLET_ZONES:
            new_type = "velocity-inlet"
        else:
            new_type = "pressure-outlet"
        try:
            bc.set_zone_type(zone_list=names, new_type=new_type)
        except Exception as e:
            logger.warning("case %s: 重设 %s -> %s 失败: %s",
                           case_id, names, new_type, e)


def _normalize_zones(solver, case_id: str) -> Dict[str, List[str]]:
    """
    把 Prime 导出的边界整理成 Fluent 可用的进出口, 返回 {短名: [zone 名]}。

    Prime 把标签拼进 zone 名且一律建成 wall。名字形态随几何而变:
    单体是 "__attrib_abr_topotype:volume_liquidinlet", 含催化剂的双体则是
    "__attrib_abr_topotype:volume_liquidoutlet___attrib_abr_topotype:volume"
    —— 关键词可能不在末尾, 所以只能按包含匹配, 不能按后缀切。
    漏掉出口的后果是 Fluent 认为"只有进口", 求解直接发散。
    """
    bc = solver.settings.setup.boundary_conditions
    try:
        wall_names = list(bc.wall.keys())
    except Exception as e:
        logger.warning("case %s: 无法读取 wall zone 列表: %s", case_id, e)
        return {}

    matched = {}
    for full in wall_names:
        low = full.lower()
        for key in INLET_ZONES + OUTLET_ZONES:
            if key in low:
                matched.setdefault(key, []).append(full)
                break

    result = {}
    for key, fulls in matched.items():
        if key in INLET_ZONES:
            new_type = "velocity-inlet"
        else:
            new_type = "pressure-outlet"
        names = []
        for i, full in enumerate(fulls):
            short = key if i == 0 else f"{key}_{i + 1}"
            if full != short:
                try:
                    solver.settings.mesh.modify_zones.zone_name(
                        zone_name=full, new_name=short)
                except Exception as e:
                    logger.warning("case %s: zone 改名失败 %s: %s",
                                   case_id, full, e)
                    continue
            names.append(short)
        if not names:
            continue
        try:
            bc.set_zone_type(zone_list=names, new_type=new_type)
            result[key] = names
        except Exception as e:
            logger.warning("case %s: zone 类型设置失败 %s -> %s: %s",
                           case_id, names, new_type, e)

    missing = [z for z in INLET_ZONES + OUTLET_ZONES if z not in result]
    logger.info("case %s: 边界整理完成 %s%s", case_id, sorted(result),
                f", 缺失 {missing}" if missing else "")
    return result


def _set_phase_velocity(solver, zone: str, phase: str, value: float) -> bool:
    """Eulerian 下速度写在相上, 混合物 momentum 是 inactive。"""
    try:
        inlet = solver.settings.setup.boundary_conditions.velocity_inlet[zone]
        phase_obj = inlet.phase[phase]
        try:
            phase_obj.momentum.velocity_magnitude.value = float(value)
            return True
        except Exception:
            phase_obj.momentum.velocity.value = float(value)
            return True
    except Exception:
        pass
    return _exec_tui(
        solver,
        "define/boundary-conditions/velocity-inlet %s %s yes yes no %s no 0"
        % (zone, phase, value))


def _set_inlet_velocity(solver, zones: List[str], value: float,
                        case_id: str) -> None:
    phases = ("water-liquid", "air", "phase-1", "phase-2")
    for zone in zones:
        ok_phases = []
        for phase in phases:
            if _set_phase_velocity(solver, zone, phase, value):
                ok_phases.append(phase)
        # 混合物通道作最后兜底 (单相时才有效)
        if not ok_phases:
            try:
                inlet = solver.settings.setup.boundary_conditions.velocity_inlet[zone]
                try:
                    inlet.momentum.velocity_magnitude.value = float(value)
                except Exception:
                    inlet.momentum.velocity.value = float(value)
                ok_phases.append("mixture")
            except Exception as e:
                logger.warning("case %s: %s 速度设置失败: %s", case_id, zone, e)
                continue
        logger.info("case %s: %s 速度 = %.4f m/s (相: %s)",
                    case_id, zone, value, ",".join(ok_phases))


_PRESSURE_FIELDS = (
    "AbsolutePressure",
    "absolute-pressure",
    "pressure",
    "Pressure",
)


def _parse_report_value(out):
    if out is None:
        return None
    if isinstance(out, (int, float)):
        return float(out)
    if isinstance(out, dict):
        if not out:
            return None
        return _parse_report_value(next(iter(out.values())))
    if isinstance(out, (list, tuple)):
        if not out:
            return None
        return _parse_report_value(out[0])
    try:
        return float(out)
    except Exception:
        return None


def _area_average(solver, field: str, zone: str):
    """面积加权平均。优先 fields.reduction + 区名, 再 report definition。"""
    try:
        red = solver.fields.reduction
        val = red.area_average(
            expression=field, locations=[zone], ctxt=solver)
        parsed = _parse_report_value(val)
        if parsed is not None:
            return parsed
    except Exception:
        pass
    try:
        from ansys.fluent.core.solver.function import reduction
        val = reduction.area_average(
            expression=field, locations=[zone], ctxt=solver)
        parsed = _parse_report_value(val)
        if parsed is not None:
            return parsed
    except Exception:
        pass
    try:
        rd = solver.settings.solution.report_definitions
        name = f"_aa_{zone}"
        try:
            rd.surface.pop(name, None)
        except Exception:
            pass
        rd.surface[name] = {
            "report_type": "surface-areaavg",
            "field": field,
            "surface_names": [zone],
        }
        out = rd.compute(report_defs=[name])
        try:
            rd.surface.pop(name, None)
        except Exception:
            pass
        return _parse_report_value(out)
    except Exception:
        return None


def _extract_pressure_drop(solver, zones) -> Optional[float]:
    """
    Eulerian 没有 TotalPressure。先读 AbsolutePressure。
    进出口都是 0 视为提取失败, 不覆盖经验压降。
    """
    pairs = []
    if "liquidinlet" in zones and "liquidoutlet" in zones:
        pairs.append((zones["liquidinlet"][0], zones["liquidoutlet"][0]))
    if "gasinlet" in zones and "gasoutlet" in zones:
        pairs.append((zones["gasinlet"][0], zones["gasoutlet"][0]))
    for field in _PRESSURE_FIELDS:
        for zin, zout in pairs:
            p_in = _area_average(solver, field, zin)
            p_out = _area_average(solver, field, zout)
            if p_in is None or p_out is None:
                continue
            dp = p_in - p_out
            if abs(dp) < 1.0:
                logger.debug("压降字段 %s @ %s/%s dp=%.4f, 视为无效",
                             field, zin, zout, dp)
                continue
            logger.info("压降字段 %s (%s-%s): pin=%.1f pout=%.1f dp=%.1f",
                        field, zin, zout, p_in, p_out, dp)
            return dp
    return None


def rtd_from_step(times, f_curve, tau_theory: float) -> Optional[Dict]:
    """
    由出口示踪剂阶跃响应 F(t) 反算 HRT 与 N。
    t_mean = ∫(1-F)dt,  σ² = 2∫t(1-F)dt - t_mean²,  N = t_mean²/σ²
    """
    if len(times) < 4 or len(times) != len(f_curve):
        return None
    fvals = [max(0.0, min(1.0, float(v))) for v in f_curve]
    i1 = i2 = 0.0
    for k in range(1, len(times)):
        dt = times[k] - times[k - 1]
        if dt <= 0:
            continue
        g0, g1 = 1.0 - fvals[k - 1], 1.0 - fvals[k]
        i1 += 0.5 * (g0 + g1) * dt
        i2 += 0.5 * (times[k - 1] * g0 + times[k] * g1) * dt
    t_mean = i1
    if t_mean <= 1e-6 or fvals[-1] < 0.15:
        return None
    var = max(2.0 * i2 - t_mean ** 2, 1e-9)
    n = t_mean ** 2 / var
    curve = []
    for i, t in enumerate(times):
        if i == 0:
            e = fvals[0] / max(t, 1e-9)
        else:
            e = (fvals[i] - fvals[i - 1]) / max(times[i] - times[i - 1], 1e-9)
        curve.append({"t_s": round(float(t), 3), "E": max(e, 0.0),
                      "F": fvals[i]})
    return {
        "hrt_s": t_mean,
        "n_cstr": max(1.0, round(n, 2)),
        "variance_s2": var,
        "f_end": fvals[-1],
        "dead_fraction": 1.0 - t_mean / max(tau_theory, 1e-9),
        "rtd": curve,
    }


def _set_uds_inlet_value(solver, zone: str, value: float) -> bool:
    """
    Eulerian 下混合物通道的 uds 是 inactive。
    必须写 phase-1 (水), 且 uds_bc = Specified Value, 否则出口一直为 0。
    """
    try:
        vi = solver.settings.setup.boundary_conditions.velocity_inlet[zone]
    except Exception:
        return False
    phases = []
    for name in ("phase-1", "mixture"):
        try:
            phases.append((name, vi.phase[name]))
        except Exception:
            continue
    if not phases:
        phases.append(("root", vi))
    for name, obj in phases:
        try:
            uds = obj.uds
            uds.uds_bc["User Scalar 0"] = "Specified Value"
            uds.uds["User Scalar 0"] = {"option": "value", "value": float(value)}
            state = uds.get_state()
            bc = (state.get("uds_bc") or {}).get("User Scalar 0", "")
            val = ((state.get("uds") or {}).get("User Scalar 0") or {}).get("value")
            if "Value" in str(bc) and val is not None and abs(float(val) - value) < 1e-9:
                logger.info("UDS 进口 %s/%s = %.3f (%s)", zone, name, value, bc)
                return True
        except Exception:
            continue
    return False


def _enable_uds(solver) -> bool:
    """按 Fluent 25.2 提示用 settings.user_defined.scalars 打开 1 个 UDS。"""
    try:
        sc = solver.settings.setup.user_defined.scalars
        sc.scalar.resize(size=1)
        try:
            sc.inlet_diffusion = False
            sc.diffusion_long = False
        except Exception:
            pass
        try:
            sc.scalar[0].domain_id = "phase-1"
        except Exception:
            try:
                sc.scalar[0].domain_id = "mixture"
            except Exception:
                pass
        try:
            sc.scalar[0].solution_zones = "all fluid zones"
            sc.scalar[0].flux_fcn = "mass flow rate"
        except Exception:
            pass
        try:
            sc.update()
        except Exception:
            pass
        try:
            mat = solver.settings.setup.materials.fluid["water-liquid"]
            mat.uds_diffusivity = {"uds-0": {"option": "constant", "value": 1e-9}}
        except Exception:
            pass
        return True
    except Exception:
        pass
    try:
        solver.tui.define.user_defined.user_defined_scalars("1")
        return True
    except Exception:
        return False


def _run_liquid_tracer(solver, zones, tau_s: float, case_id: str,
                       out_dir, n_steps: Optional[int] = None) -> Optional[Dict]:
    """
    冻结动量后做液相示踪阶跃。只在 liquidinlet 注入、liquidoutlet 监测。
    气口保持原状, 不把气体当水灌进去。
    """
    if "liquidinlet" not in zones or "liquidoutlet" not in zones:
        logger.warning("case %s: 缺少液相进出口, 跳过示踪", case_id)
        return None
    zin = zones["liquidinlet"][0]
    zout = zones["liquidoutlet"][0]
    steps = int(n_steps or RTD_TRACE_STEPS)
    dt = max(float(tau_s) * RTD_TRACE_TAU_SPAN / steps, 1e-3)
    stamp = int(time.time())
    rpt = Path(out_dir) / f"uds_{case_id}_{stamp}.out"
    rpt_gas = None

    if not _enable_uds(solver):
        logger.warning("case %s: 无法打开 UDS", case_id)
        return None
    if not _set_uds_inlet_value(solver, zin, 1.0):
        logger.warning("case %s: 进口 UDS 设值失败", case_id)
        return None
    if "gasinlet" in zones:
        _set_uds_inlet_value(solver, zones["gasinlet"][0], 0.0)
    logger.info("case %s: UDS 已打开, 进口 %s = 1", case_id, zin)

    try:
        eq = solver.settings.solution.controls.equations
        for key in list(eq.get_state()):
            if "uds" not in str(key).lower():
                eq[key] = False
    except Exception as e:
        logger.warning("case %s: 冻结流场失败: %s", case_id, e)

    try:
        solver.settings.setup.general.solver.time = "unsteady-1st-order"
    except Exception:
        _exec_tui(solver, "define/models/unsteady-1st-order yes")

    try:
        rd = solver.settings.solution.report_definitions
        field = "phase-1-uds-0-scalar"
        created = False
        for rtype, fname in (("surface-massavg", field),
                             ("surface-areaavg", field),
                             ("surface-areaavg", "uds-0-scalar")):
            try:
                rd.surface["uds_out"] = {
                    "report_type": rtype,
                    "field": fname,
                    "surface_names": [zout],
                }
                field = fname
                created = True
                break
            except Exception:
                continue
        if not created:
            raise RuntimeError("无法创建 UDS 监测")
        logger.info("case %s: UDS 监测字段 %s @ %s", case_id, field, zout)
        solver.settings.solution.monitor.report_files["uds_out_file"] = {
            "report_defs": ["uds_out"],
            "file_name": str(rpt).replace("\\", "/"),
            "frequency": 1,
        }
        if "gasoutlet" in zones:
            try:
                gout = zones["gasoutlet"][0]
                rpt_gas = Path(out_dir) / f"uds_{case_id}_gas_{stamp}.out"
                rd.surface["uds_gas"] = {
                    "report_type": "surface-areaavg",
                    "field": field,
                    "surface_names": [gout],
                }
                solver.settings.solution.monitor.report_files["uds_gas_file"] = {
                    "report_defs": ["uds_gas"],
                    "file_name": str(rpt_gas).replace("\\", "/"),
                    "frequency": 1,
                }
            except Exception as e:
                logger.debug("case %s: gasoutlet 监测跳过: %s", case_id, e)
                rpt_gas = None
    except Exception as e:
        logger.warning("case %s: UDS 监测创建失败: %s", case_id, e)
        return None

    try:
        tc = solver.settings.solution.run_calculation.transient_controls
        tc.time_step_size = dt
        solver.settings.solution.run_calculation.dual_time_iterate(
            time_step_count=steps, max_iter_per_step=RTD_ITERS_PER_STEP)
    except Exception as e:
        logger.warning("case %s: 示踪瞬态失败: %s", case_id, e)
        return None

    def _read_uds(path):
        times, vals = [], []
        if not path or not Path(path).exists():
            return times, vals
        for line in Path(path).read_text(errors="replace").splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                step, v = int(float(parts[0])), float(parts[-1])
            except ValueError:
                continue
            times.append(step * dt)
            vals.append(v)
        return times, vals

    times, vals = _read_uds(rpt)
    t_gas, v_gas = _read_uds(rpt_gas)
    if v_gas and (not vals or v_gas[-1] > vals[-1]):
        logger.info("case %s: 改用 gasoutlet 示踪 (F_end=%.4f > liquidoutlet %.4f)",
                    case_id, v_gas[-1], vals[-1] if vals else -1)
        times, vals = t_gas, v_gas
    if not times:
        logger.warning("case %s: 示踪监测文件未生成", case_id)
        return None
    f_last = vals[-1] if vals else None
    logger.info("case %s: 示踪点数=%d, F_end=%s",
                case_id, len(vals), None if f_last is None else round(f_last, 4))
    metrics = rtd_from_step(times, vals, tau_s)
    if not metrics:
        logger.warning("case %s: 示踪曲线无法积分 (点数=%d, F_end=%s)",
                       case_id, len(vals), f_last)
        return None
    logger.info("case %s: 示踪 HRT=%.1f s (理论 %.1f), N=%.2f, F_end=%.3f, 死区=%.1f%%",
                case_id, metrics["hrt_s"], tau_s, metrics["n_cstr"],
                metrics["f_end"], metrics["dead_fraction"] * 100.0)
    return metrics


def _try_real_fluent(mesh_path, case_id, out_dir, v_liquid: float,
                     v_gas: float, has_catalyst: bool = False,
                     reactor_height: float = 0.0,
                     catalyst_bed_height: float = 0.0,
                     mesh_unit_scale: float = 1000.0,
                     tau_s: float = 0.0) -> Optional[Dict]:
    """
    真实 PyFluent 求解: Eulerian 双相 + k-epsilon standard + 重力 -Y。

    进气口空气、进液口水; 出气/出液均为压力出口。
    有床层时按 Y 分离 catalyst cell zone 再加 Ergun 多孔。写出 result cas.h5。
    """
    solver = None
    case_out = Path(out_dir) / f"result_{case_id}.cas.h5"
    try:
        solver = launch_solver_session()
        mesh_path = str(mesh_path)
        if mesh_path.endswith((".cas.h5", ".cas")):
            try:
                solver.settings.file.read_case(file_name=mesh_path)
            except Exception:
                solver.settings.file.read_mesh(file_name=mesh_path)
        else:
            solver.settings.file.read_mesh(file_name=mesh_path)

        # unit_scale=1000 表示网格还是毫米, 缩到米; scdocx 米制则不缩
        scale = 1.0 / max(float(mesh_unit_scale or 1000.0), 1e-12)
        if abs(scale - 1.0) > 1e-6:
            try:
                solver.settings.mesh.scale(
                    x_scale=scale, y_scale=scale, z_scale=scale)
                logger.info("case %s: 网格缩放 ×%.6g (unit_scale=%.0f)",
                            case_id, scale, mesh_unit_scale)
            except Exception as e:
                logger.warning("case %s: 网格缩放失败: %s", case_id, e)

        zones = _normalize_zones(solver, case_id)
        if not any(z in zones for z in INLET_ZONES):
            logger.error("case %s: 未识别到任何进口 zone, 放弃真实求解", case_id)
            return None
        if not any(z in zones for z in OUTLET_ZONES):
            logger.error("case %s: 未识别到任何出口 zone, 放弃真实求解", case_id)
            return None

        _set_gravity(solver, case_id)
        try:
            solver.settings.setup.models.viscous.model = "k-epsilon"
            try:
                solver.settings.setup.models.viscous.k_epsilon_model = "standard"
            except Exception:
                _exec_tui(solver, "define/models/viscous ke-standard yes")
        except Exception as e:
            logger.warning("case %s: 湍流模型设置失败: %s", case_id, e)

        _copy_materials(solver, case_id)
        # 按 Y 分离必须在开 Eulerian 之前, 否则 TUI 已处于 eof 状态
        if has_catalyst and catalyst_bed_height > 0:
            bed = _separate_bed_zone(
                solver, reactor_height, catalyst_bed_height, case_id)
            # 多孔赶在开 Eulerian 之前写, 单相 fluid 面板才是 active
            if bed:
                _apply_porous(solver, bed, case_id)
        _enable_eulerian(solver, case_id)
        # 开多相后 Fluent 可能把边界类型打回 wall, 按已识别短名再设一次
        _reapply_zone_types(solver, zones, case_id)
        _apply_cell_zones(solver, has_catalyst, case_id)

        if "liquidinlet" in zones:
            _set_inlet_velocity(solver, zones["liquidinlet"], v_liquid, case_id)
            for z in zones["liquidinlet"]:
                _set_phase_volume_fraction(solver, z, 0.0, case_id)
        if "gasinlet" in zones:
            _set_inlet_velocity(solver, zones["gasinlet"], v_gas, case_id)
            for z in zones["gasinlet"]:
                _set_phase_volume_fraction(solver, z, 1.0, case_id)

        solver.settings.solution.initialization.hybrid_initialize()
        solver.settings.solution.run_calculation.iter_count = FLUENT_ITERATIONS
        solver.settings.solution.run_calculation.calculate()

        dp = _extract_pressure_drop(solver, zones)
        if dp is None:
            logger.warning("case %s: 压降提取失败, 摩擦分项留空", case_id)

        tracer = None
        if ENABLE_UDS_TRACER and tau_s > 0:
            tracer = _run_liquid_tracer(solver, zones, tau_s, case_id, out_dir)

        written = ""
        try:
            solver.settings.file.write_case_data(file_name=str(case_out))
            if case_out.exists():
                written = str(case_out)
        except Exception as e:
            logger.warning("case %s: 写出 cas.h5 失败: %s", case_id, e)

        out = {"pressure_drop_pa": dp, "case_file": written}
        if tracer:
            out["hrt_s"] = tracer["hrt_s"]
            out["n_cstr"] = tracer["n_cstr"]
            out["rtd"] = tracer["rtd"]
            out["rtd_f_end"] = tracer["f_end"]
        return out
    except Exception as e:
        logger.error("case %s: PyFluent 求解异常: %s", case_id, e)
        return None
    finally:
        if solver is not None:
            try:
                solver.exit()
            except Exception:
                pass


if __name__ == "__main__":
    from common.paths import add_src_to_syspath, ensure_project_dirs
    add_src_to_syspath()
    ensure_project_dirs()
    demo = run_fluent(4.0, 0.8, liquid_flow_m3h=1.2, gas_flow_m3h=6.0,
                      has_catalyst=True, catalyst_bed_height=1.2,
                      case_id="demo", mock=True)
    logger.info("HRT=%.1f s, N=%.2f, ΔP=%.0f Pa, 持气率=%.3f",
                demo["hrt_s"], demo["n_cstr"],
                demo["pressure_drop_pa"], demo["gas_holdup"])
