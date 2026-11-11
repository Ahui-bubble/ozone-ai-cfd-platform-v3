# -*- coding: utf-8 -*-
"""
模块3 之一: 化学反应网络求解器 (crn_ode_solver.py)

设计思想 (CFD-CRN 解耦):
    把复杂化学反应直接塞进 CFD, 求解代价高且极易不收敛。本平台改为解耦:
    CFD 只负责给出宏观流场特征 (HRT 与等效串联釜数 N),
    化学部分交给这里的稳态代数网络秒级求解。
    同一个工况从"数小时"降到"毫秒", 才有可能高通量造出上千组数据。

化学网络假定 (连串反应):
    A (特征污染物) --k1--> B (中间产物) --k2--> C (矿化产物 CO2 + H2O)
    这是催化臭氧氧化的典型降解路径: 母体先被打断成小分子有机物,
    再被继续氧化至彻底矿化。

反应器模型:
    N 个等体积全混釜串联。N 取 CFD 给出的等效釜数四舍五入后的整数。
    达标判断和臭氧用量用本网络的稳态代数解, 不用公示一级串联釜公式,
    二者差异来自反应网络与 COD 定义不同, 不是沟流/短路修正。

    第 i 釜稳态物料衡算 (τ = HRT / N):
        A = A_in / (1 + k1·τ)
        B = (B_in + k1·τ·A) / (1 + k2·τ)
        C = C_in + k2·τ·B
    进水 A=COD0, B=0, C=0; 上一釜出口即下一釜进口。

COD 去除率:
    C 已矿化不再贡献 COD; 出水 COD = 1.0·A + 0.6·B。
    R = 1 − COD_out / COD0。
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import get_logger

logger = get_logger("crn_ode_solver")

DEFAULT_N_CSTR = 3        # 串联釜数, 与模块1 提供的 RTD 拟合值对应
COD_EQ_A = 1.0            # 特征污染物 A 的 COD 当量 (基准)
COD_EQ_B = 0.6            # 中间产物 B 的 COD 当量, 小于 A
TIS_FORMULA = "R = 1 - (1 + k1·HRT/N)^(-N)"
CRN_FORMULA = (
    "按 N=round(N_CFD) 级串联逐步计算（不可只代一次 τ=HRT/N）："
    "每一级 A=A_in/(1+k1·τ), B=(B_in+k1·τ·A)/(1+k2·τ), C=C_in+k2·τ·B；"
    "τ=HRT/N；进水 A=COD0,B=C=0；出水 COD=1.0·A+0.6·B；R=1-COD_out/COD0"
)


def tanks_in_series_removal(k1: float, hrt_min: float, n_cstr: float) -> float:
    """公示串联釜公式。k1: 1/min, HRT: min, N 可为小数。"""
    n = max(float(n_cstr), 1e-9)
    tau = max(float(hrt_min), 1e-12)
    k = max(float(k1), 0.0)
    return float(1.0 - (1.0 + k * tau / n) ** (-n))


def invert_hrt_crn(
    k1: float,
    k2: float,
    n_cstr: float,
    initial_cod: float,
    target_removal: float,
    k_scale: float = 1.0,
    hrt_hi: float = 400.0,
) -> Dict:
    """反推达到目标 CRN 去除率所需的 HRT (min)。"""
    target = min(max(float(target_removal), 0.05), 0.995)
    lo, hi = 0.5, float(hrt_hi)
    sol_hi = solve_n_cstr(
        hi, k1, k2, initial_cod, n_cstr=n_cstr, k_scale=k_scale)
    r_hi = float(sol_hi["final_cod_removal_rate"])
    if r_hi + 1e-6 < target:
        return {"hrt_min": hi, "reachable": False, "achieved": r_hi}
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        r = float(solve_n_cstr(
            mid, k1, k2, initial_cod, n_cstr=n_cstr, k_scale=k_scale
        )["final_cod_removal_rate"])
        if r >= target:
            hi = mid
        else:
            lo = mid
    sol = solve_n_cstr(hi, k1, k2, initial_cod, n_cstr=n_cstr, k_scale=k_scale)
    return {
        "hrt_min": float(hi),
        "reachable": True,
        "achieved": float(sol["final_cod_removal_rate"]),
    }


def invert_k_tanks_in_series(
    hrt_min: float, n_cstr: float, target_removal: float,
) -> float:
    """由公示公式反推达到目标去除率所需的 k1 (1/min)。"""
    target = min(max(float(target_removal), 1e-6), 0.999)
    n = max(float(n_cstr), 1e-9)
    tau = max(float(hrt_min), 1e-12)
    remain = max(1.0 - target, 1e-12)
    return float((n / tau) * (remain ** (-1.0 / n) - 1.0))


def _steady_cstr_outlet(feed, tau: float, k1: float, k2: float) -> List[float]:
    """单釜稳态出口。A=A_in/(1+k1τ), B=(B_in+k1τ A)/(1+k2τ), C=C_in+k2τ B。"""
    a_in, b_in, c_in = feed
    a = a_in / (1.0 + k1 * tau)
    b = (b_in + k1 * tau * a) / (1.0 + k2 * tau)
    c = c_in + k2 * tau * b
    return [max(float(a), 0.0), max(float(b), 0.0), max(float(c), 0.0)]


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
    求解 N 釜串联两步反应的稳态代数解, 返回浓度与 COD 去除率。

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

    n_cfd = float(n_cstr)
    n = max(1, int(round(n_cfd)))
    tau = hrt_min / n

    feed = [float(initial_cod), 0.0, 0.0]
    stage_profile = []
    for stage in range(1, n + 1):
        outlet = _steady_cstr_outlet(feed, tau, float(k1), float(k2))
        stage_profile.append({"stage": stage, "c_a": outlet[0],
                              "c_b": outlet[1], "c_c": outlet[2]})
        feed = outlet

    c_a, c_b, c_c = feed
    final_cod = COD_EQ_A * c_a + float(cod_eq_b) * c_b
    removal = 1.0 - final_cod / initial_cod
    return {
        "hrt_min": float(hrt_min),
        "n_cfd": n_cfd,
        "n_cstr": n,
        "tau_per_stage_min": tau,
        "k1": float(k1),
        "k2": float(k2),
        "k_scale": float(k_scale),
        "cod_eq_a": COD_EQ_A,
        "cod_eq_b": float(cod_eq_b),
        "formula": CRN_FORMULA,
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
