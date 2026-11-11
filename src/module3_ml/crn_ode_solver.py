# -*- coding: utf-8 -*-
"""
模块3 之一: 化学反应网络求解器 (crn_ode_solver.py)

设计思想 (CFD-CRN 解耦):
    把复杂化学反应直接塞进 CFD, 求解代价高且极易不收敛。本平台改为解耦:
    CFD 只负责给出宏观流场特征 (HRT 与等效串联釜数 N),
    化学部分交给这里的常微分方程组 (ODEs) 秒级求解。
    同一个工况从"数小时"降到"毫秒", 才有可能高通量造出上千组数据。

化学网络假定 (连串反应):
    A (特征污染物) --k1--> B (中间产物) --k2--> C (矿化产物 CO2 + H2O)
    这是催化臭氧氧化的典型降解路径: 母体先被打断成小分子有机物,
    再被继续氧化至彻底矿化。

反应器模型:
    N 个等体积 CSTR 串联 (默认 N=3) 近似真实反应器的非理想流动。
    第 i 个釜的物料平衡 (单位停留时间 τ_i = HRT / N):
        dC_A/dt = (C_A,in - C_A)/τ_i - k1·C_A
        dC_B/dt = (C_B,in - C_B)/τ_i + k1·C_A - k2·C_B
        dC_C/dt = (C_C,in - C_C)/τ_i + k2·C_B
    逐釜积分到稳态, 上一釜出口即下一釜进口。

COD 去除率:
    C 已矿化不再贡献 COD; A 与 B 按各自 COD 当量折算,
    中间产物 B 的 COD 当量系数 (COD_EQ_B) 默认 0.6, 即 B 比母体易降解、
    单位摩尔耗氧更少。这一步是"代表物等效换算"的落点。
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.integrate import solve_ivp

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import get_logger

logger = get_logger("crn_ode_solver")

DEFAULT_N_CSTR = 3        # 串联釜数, 与模块1 提供的 RTD 拟合值对应
COD_EQ_A = 1.0            # 特征污染物 A 的 COD 当量 (基准)
COD_EQ_B = 0.6            # 中间产物 B 的 COD 当量, 小于 A
STEADY_TIME_FACTOR = 12.0  # 积分时长 = 该系数 × 单釜停留时间, 确保到稳态
TIS_FORMULA = "R = 1 - (1 + k1·HRT/N)^(-N)"


def tanks_in_series_removal(k1: float, hrt_min: float, n_cstr: float) -> float:
    """公示串联釜公式。k1: 1/min, HRT: min, N 可为小数。"""
    n = max(float(n_cstr), 1e-9)
    tau = max(float(hrt_min), 1e-12)
    k = max(float(k1), 0.0)
    return float(1.0 - (1.0 + k * tau / n) ** (-n))


def invert_k_tanks_in_series(
    hrt_min: float, n_cstr: float, target_removal: float,
) -> float:
    """由公示公式反推达到目标去除率所需的 k1 (1/min)。"""
    target = min(max(float(target_removal), 1e-6), 0.999)
    n = max(float(n_cstr), 1e-9)
    tau = max(float(hrt_min), 1e-12)
    remain = max(1.0 - target, 1e-12)
    return float((n / tau) * (remain ** (-1.0 / n) - 1.0))


def _cstr_odes(t, y, tau: float, k1: float, k2: float, feed) -> List[float]:
    """
    单个 CSTR 的 ODE 右端项。

    y = [C_A, C_B, C_C]; feed 为该釜进料浓度 (上一釜出口)。
    停留项 (C_in - C)/tau 与反应项叠加, 积分到 dy/dt≈0 即稳态出口浓度。
    """
    c_a, c_b, c_c = y
    f_a, f_b, f_c = feed
    d_a = (f_a - c_a) / tau - k1 * c_a
    d_b = (f_b - c_b) / tau + k1 * c_a - k2 * c_b
    d_c = (f_c - c_c) / tau + k2 * c_b
    return [d_a, d_b, d_c]


def solve_n_cstr(
    hrt_min: float,
    k1: float,
    k2: float,
    initial_cod: float,
    n_cstr: int = DEFAULT_N_CSTR,
    cod_eq_b: float = COD_EQ_B,
    k_scale: float = 1.0,
) -> Dict:
    """
    求解 N-CSTR 串联下的连串反应, 返回最终浓度与 COD 去除率。

    参数:
        hrt_min      反应器有效停留时间 (min), 由模块1 CFD 提供
        k1, k2       本征动力学常数 (1/min), 由模块2 文献挖掘提供
        initial_cod  进水特征污染物浓度 (以 COD 计, mg/L)
        n_cstr       串联釜数 (非整数会向上取整为整数釜)
        cod_eq_b     中间产物 B 的 COD 当量系数
        k_scale      技术强化倍率 (催化剂×堆积×气泡), 作用于 k1 与 k2

    返回:
        dict: c_a / c_b / c_c / final_cod / final_cod_removal_rate / stage_profile
    """
    if hrt_min <= 0:
        raise ValueError(f"HRT 必须为正: {hrt_min}")
    if initial_cod <= 0:
        raise ValueError(f"初始 COD 必须为正: {initial_cod}")
    if k1 < 0 or k2 < 0:
        raise ValueError(f"动力学常数不能为负: k1={k1}, k2={k2}")
    if k_scale <= 0:
        raise ValueError(f"k 倍率必须为正: {k_scale}")
    k1 = float(k1) * float(k_scale)
    k2 = float(k2) * float(k_scale)

    n = max(1, int(round(n_cstr)))
    tau = hrt_min / n
    t_span = (0.0, tau * STEADY_TIME_FACTOR)

    feed = [float(initial_cod), 0.0, 0.0]
    stage_profile = []
    for stage in range(1, n + 1):
        sol = solve_ivp(
            _cstr_odes, t_span, feed,
            args=(tau, float(k1), float(k2), tuple(feed)),
            method="LSODA", rtol=1e-8, atol=1e-10, dense_output=False)
        if not sol.success:
            raise RuntimeError(f"第 {stage} 釜 ODE 求解失败: {sol.message}")
        # 取积分末端即该釜稳态出口浓度
        outlet = [max(float(v), 0.0) for v in sol.y[:, -1]]
        stage_profile.append({"stage": stage, "c_a": outlet[0],
                              "c_b": outlet[1], "c_c": outlet[2]})
        feed = outlet

    c_a, c_b, c_c = feed
    # 出水 COD = A 全额 + B 折算; C 已矿化不计
    final_cod = COD_EQ_A * c_a + cod_eq_b * c_b
    removal = 1.0 - final_cod / initial_cod
    return {
        "hrt_min": hrt_min,
        "n_cstr": n,
        "tau_per_stage_min": tau,
        "k1": float(k1),
        "k2": float(k2),
        "k_scale": float(k_scale),
        "initial_cod": float(initial_cod),
        "c_a": c_a,
        "c_b": c_b,
        "c_c": c_c,
        "final_cod": final_cod,
        "final_cod_removal_rate": float(np.clip(removal, 0.0, 1.0)),
        "stage_profile": stage_profile,
    }


def solve_from_cfd(
    reactor_volume_m3: float,
    flow_rate_m3h: float,
    initial_cod: float,
    k1: float,
    k2: float,
    n_cstr: Optional[float] = None,
    k_scale: float = 1.0,
) -> Dict:
    """
    以 CFD 输出为入口的便捷封装: HRT = V / Q。

    n_cstr 缺省时用默认 3; 若模块1 给出了 RTD 拟合的 N, 直接传入更准。
    """
    if flow_rate_m3h <= 0:
        raise ValueError(f"流量必须为正: {flow_rate_m3h}")
    hrt_min = reactor_volume_m3 / flow_rate_m3h * 60.0
    return solve_n_cstr(hrt_min, k1, k2, initial_cod,
                        n_cstr=n_cstr or DEFAULT_N_CSTR, k_scale=k_scale)


def plug_flow_reference(hrt_min: float, k1: float, initial_cod: float) -> float:
    """
    平推流 (PFR) 下仅考虑 A 消失的理想去除率, 用作 N-CSTR 结果的上界参考。
    实际 N-CSTR 结果应低于该值, 可用于快速判断求解是否离谱。
    """
    return float(np.clip(1.0 - np.exp(-k1 * hrt_min), 0.0, 1.0))


if __name__ == "__main__":
    from common.paths import ensure_project_dirs
    ensure_project_dirs()

    demo = solve_n_cstr(hrt_min=37.5, k1=0.08, k2=0.03,
                        initial_cod=800.0, n_cstr=3)
    logger.info("HRT=%.1f min, N=%d, 单釜 τ=%.2f min",
                demo["hrt_min"], demo["n_cstr"], demo["tau_per_stage_min"])
    for stage in demo["stage_profile"]:
        logger.info("  第 %d 釜出口: A=%.2f  B=%.2f  C=%.2f mg/L",
                    stage["stage"], stage["c_a"], stage["c_b"], stage["c_c"])
    logger.info("出水 COD=%.2f mg/L, 去除率=%.2f%%",
                demo["final_cod"], demo["final_cod_removal_rate"] * 100)
    logger.info("平推流理想上界=%.2f%%",
                plug_flow_reference(37.5, 0.08, 800.0) * 100)
