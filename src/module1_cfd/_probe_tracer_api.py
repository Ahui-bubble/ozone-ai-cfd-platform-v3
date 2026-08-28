"""
一次性原型 (最终验证): 单个 case 跑通稳态液相流场 + 冻结流场瞬态示踪剂 RTD。

与前几轮的差别:
    1. 进口 UDS 边界从默认的 Specified Flux 改成 Specified Value 并给 1,
       这是前一轮出口浓度 240 步全为 0 的原因;
    2. 气口封为壁面, 只解液相。把气体体积流量当水注入会让气口动量主导流场
       (质量流率差三个量级), 得到的停留时间分布没有物理意义;
    3. 材料换成 water-liquid, 此前一直用 Fluent 默认的 air。
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.paths import MESH_DIR, PROJECT_ROOT  # noqa: E402

WORK = PROJECT_ROOT / "cfd_workspace"
PROBE_LOG = WORK / "probe_tracer_api.log"
RPT_FILE = WORK / "probe_uds_out.out"
_lines = []

# case_01: H=2.0 D=0.5 液 0.5 m3/h, 进液管 d=0.05
H, D, Q_L, D_LIQ = 2.0, 0.5, 0.5, 0.05
TAU_S = (math.pi * (D / 2) ** 2 * H) / (Q_L / 3600.0)
N_STEPS = 240
DT = 3.0 * TAU_S / N_STEPS
STEADY_ITER = 300


def log(msg):
    _lines.append(str(msg))
    PROBE_LOG.write_text("\n".join(_lines) + "\n", encoding="utf-8")
    print(msg)


def rtd_metrics(times, f_curve, tau_theory):
    """
    由阶跃响应 F(t) 反算停留时间分布特征。

    F 是出口示踪剂归一化浓度 (进口阶跃到 1)。对阶跃响应:
        t_mean = ∫(1-F)dt
        σ²     = 2∫t(1-F)dt - t_mean²
        N      = t_mean²/σ²      (串联釜数)
    死区比例用实测平均停留时间相对理论值的亏损衡量, 亏损说明部分容积没参与流动。
    """
    i1 = i2 = 0.0
    for k in range(1, len(times)):
        dt = times[k] - times[k - 1]
        g0, g1 = 1.0 - f_curve[k - 1], 1.0 - f_curve[k]
        i1 += 0.5 * (g0 + g1) * dt
        i2 += 0.5 * (times[k - 1] * g0 + times[k] * g1) * dt
    t_mean = i1
    var = max(2.0 * i2 - t_mean ** 2, 1e-9)
    n = t_mean ** 2 / var
    return {
        "t_mean_s": t_mean,
        "variance_s2": var,
        "n_real": n,
        "dead_fraction": 1.0 - t_mean / tau_theory,
        "f_end": f_curve[-1] if f_curve else 0.0,
    }


def main():
    import ansys.fluent.core as pyfluent
    mesh = MESH_DIR / "mesh_case_01.cas.h5"
    log(f"mesh={mesh.name} tau_theory={TAU_S:.1f}s dt={DT:.2f}s steps={N_STEPS}")
    if RPT_FILE.exists():
        RPT_FILE.unlink()

    from module1_cfd.fluent_runner import launch_solver_session
    solver = launch_solver_session()
    try:
        solver.settings.file.read_case(file_name=str(mesh))
        solver.settings.mesh.scale(x_scale=0.001, y_scale=0.001, z_scale=0.001)

        bc = solver.settings.setup.boundary_conditions
        found = {}
        for full in list(bc.wall.keys()):
            low = full.lower()
            for k in ("liquidinlet", "gasinlet", "liquidoutlet", "gasoutlet"):
                if k in low:
                    found.setdefault(k, []).append(full)
                    break
        for k, fulls in found.items():
            for i, full in enumerate(fulls):
                short = k if i == 0 else f"{k}_{i+1}"
                if full != short:
                    solver.settings.mesh.modify_zones.zone_name(
                        zone_name=full, new_name=short)
        # 只把液相进出口设成流动边界, 气口保持 wall
        bc.set_zone_type(zone_list=["liquidinlet"], new_type="velocity-inlet")
        bc.set_zone_type(zone_list=["liquidoutlet"], new_type="pressure-outlet")
        log(f"zones found={sorted(found)}; 气口保持 wall, 只解液相")

        # 材料
        solver.settings.setup.materials.database.copy_by_name(
            type="fluid", name="water-liquid")
        czc = solver.settings.setup.cell_zone_conditions
        for z in list(czc.fluid.keys()):
            czc.fluid[z].material = "water-liquid"
        log("材料设为 water-liquid")

        # 稳态
        solver.settings.setup.models.viscous.model = "k-epsilon"
        v_liq = (Q_L / 3600.0) / (math.pi * (D_LIQ / 2) ** 2)
        vi = bc.velocity_inlet["liquidinlet"]
        vi.momentum.velocity_magnitude.value = float(v_liq)
        log(f"进液速度 {v_liq:.4f} m/s")

        solver.settings.solution.initialization.hybrid_initialize()
        solver.settings.solution.run_calculation.iter_count = STEADY_ITER
        solver.settings.solution.run_calculation.calculate()
        log("稳态求解完成")

        # UDS
        solver.execute_tui(
            "/define/user-defined/user-defined-scalars 1 no no yes none\n")
        eq = solver.settings.solution.controls.equations
        log(f"equations: {eq.get_state()}")

        # 进口: 指定值而非默认的零通量
        vi.uds.uds_bc["User Scalar 0"] = "Specified Value"
        vi.uds.uds["User Scalar 0"] = {"option": "value", "value": 1.0}
        log(f"进口 uds 设定后: {vi.uds.get_state()}")

        # 冻结流场
        for key in list(eq.get_state()):
            if "uds" not in key.lower():
                eq[key] = False
        log(f"冻结后 equations: {eq.get_state()}")

        solver.settings.setup.general.solver.time = "unsteady-1st-order"

        rd = solver.settings.solution.report_definitions
        rd.surface["uds_out"] = {
            "report_type": "surface-areaavg",
            "field": "uds-0-scalar",
            "surface_names": ["liquidoutlet"],
        }
        solver.settings.solution.monitor.report_files["uds_out_file"] = {
            "report_defs": ["uds_out"],
            "file_name": str(RPT_FILE).replace("\\", "/"),
            "frequency": 1,
        }
        tc = solver.settings.solution.run_calculation.transient_controls
        tc.time_step_size = DT
        solver.settings.solution.run_calculation.dual_time_iterate(
            time_step_count=N_STEPS, max_iter_per_step=8)
        log("瞬态示踪完成")

        # 解析监测文件
        times, vals = [], []
        for line in RPT_FILE.read_text(errors="replace").splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            try:
                step, v = int(parts[0]), float(parts[1])
            except ValueError:
                continue
            times.append(step * DT)
            vals.append(v)
        log(f"曲线点数 {len(vals)}, 末值 F={vals[-1] if vals else 'NA'}")
        if vals:
            m = rtd_metrics(times, vals, TAU_S)
            log(f"理论 HRT      = {TAU_S:.1f} s")
            log(f"实测平均停留   = {m['t_mean_s']:.1f} s")
            log(f"方差          = {m['variance_s2']:.1f} s2")
            log(f"真实 N        = {m['n_real']:.2f}  (经验式给的是 2.73)")
            log(f"死区比例      = {m['dead_fraction']*100:.1f}%")
            log(f"曲线末值 F    = {m['f_end']:.4f}  (接近 1 才说明积分未截断)")
            step = max(len(vals) // 12, 1)
            log("F 曲线采样: " + ", ".join(
                f"{times[i]/TAU_S:.2f}tau:{vals[i]:.3f}"
                for i in range(0, len(vals), step)))
        log("PROBE_DONE")
    finally:
        try:
            solver.exit()
        except Exception:
            pass


if __name__ == "__main__":
    main()
