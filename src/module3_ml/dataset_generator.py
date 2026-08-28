# -*- coding: utf-8 -*-
"""
模块3 之二: 数据集批量生成引擎 (dataset_generator.py)

职责:
    用拉丁超立方抽样 (LHS) 在 5 维工况空间里铺 1000 组样本, 多进程调用
    crn_ode_solver 算出对应的 COD 去除率, 拼成代理模型的训练集
    data/database/surrogate_dataset.csv。

为什么用 LHS 而不是纯随机:
    纯随机抽样在高维空间容易出现聚集与空洞, 1000 个点里有效信息不足。
    LHS 保证每一维都被均匀分层覆盖, 同样的样本量能显著提升代理模型精度。

输入特征空间 X:
    reactor_volume (m³)  反应器有效容积
    flow_rate (m³/h)     处理流量
    initial_cod (mg/L)   进水等效 COD
    k1 (1/min)           A->B 本征动力学常数
    k2 (1/min)           B->C 本征动力学常数
    衍生量 HRT = reactor_volume / flow_rate (换算为 min)

输出 Y:
    final_cod_removal_rate
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import (
    SURROGATE_DATASET_CSV, ensure_dir, ensure_project_dirs, get_logger,
)
from module3_ml.crn_ode_solver import DEFAULT_N_CSTR, solve_n_cstr

logger = get_logger("dataset_generator")

# 参数空间边界 (依据工程常见量级设定)
PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "reactor_volume": (0.3, 15.0),    # m³
    "flow_rate": (0.3, 45.0),         # m³/h
    "initial_cod": (100.0, 2500.0),   # mg/L
    "k1": (0.01, 0.30),               # 1/min
    "k2": (0.005, 0.15),              # 1/min
}
# HRT 合理区间 (min): 过短没反应、过长无工程意义, 超界样本直接丢弃
HRT_RANGE_MIN = (5.0, 240.0)


def latin_hypercube(n_samples: int, bounds: Dict[str, Tuple[float, float]],
                    seed: int = 2026) -> pd.DataFrame:
    """
    拉丁超立方抽样。

    每一维切成 n_samples 个等概率层, 每层随机取一点后独立打乱各维顺序,
    这样任意一维的投影都是均匀分层的。优先用 scipy 的 qmc 实现, 缺失时手写。
    """
    keys = list(bounds.keys())
    dim = len(keys)
    try:
        from scipy.stats import qmc
        sampler = qmc.LatinHypercube(d=dim, seed=seed)
        unit = sampler.random(n=n_samples)
        logger.info("使用 scipy.stats.qmc.LatinHypercube 抽样")
    except Exception as e:
        logger.warning("scipy qmc 不可用 (%s), 使用手写 LHS", e)
        rng = np.random.default_rng(seed)
        unit = np.zeros((n_samples, dim))
        for j in range(dim):
            strata = (np.arange(n_samples) + rng.random(n_samples)) / n_samples
            unit[:, j] = rng.permutation(strata)

    data = {}
    for j, key in enumerate(keys):
        low, high = bounds[key]
        data[key] = low + unit[:, j] * (high - low)
    return pd.DataFrame(data)


MAX_RESAMPLE_ROUNDS = 8


def _evaluate(args: Tuple[int, Dict]) -> Optional[Dict]:
    """
    单个样本的求解任务 (供多进程调用)。

    必须是模块级函数, 否则 Windows 下 spawn 方式无法 pickle。
    求解失败的样本返回 None, 由主进程剔除, 不让个别异常污染数据集。
    """
    idx, row = args
    try:
        if row.get("hrt_min"):
            hrt_min = float(row["hrt_min"])
        else:
            hrt_min = row["reactor_volume"] / row["flow_rate"] * 60.0
        if not HRT_RANGE_MIN[0] <= hrt_min <= HRT_RANGE_MIN[1]:
            return None
        n_in = row.get("n_cstr") or DEFAULT_N_CSTR
        result = solve_n_cstr(
            hrt_min=hrt_min, k1=row["k1"], k2=row["k2"],
            initial_cod=row["initial_cod"],
            n_cstr=n_in)
        return {
            "sample_id": idx,
            "reactor_volume": row["reactor_volume"],
            "flow_rate": row["flow_rate"],
            "initial_cod": row["initial_cod"],
            "k1": row["k1"],
            "k2": row["k2"],
            "hrt_min": hrt_min,
            "n_cstr": result["n_cstr"],
            "final_cod": result["final_cod"],
            "final_cod_removal_rate": result["final_cod_removal_rate"],
        }
    except Exception:
        return None


def _evaluate_batch(tasks: List[Tuple[int, Dict]], n_workers: int) -> List[Dict]:
    """并行求解一批样本, 返回有效结果 (超界与失败样本已剔除)。"""
    if n_workers <= 1:
        return [r for r in (_evaluate(t) for t in tasks) if r]
    results: List[Dict] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_evaluate, t) for t in tasks]
        for future in as_completed(futures):
            result = future.result()
            if result:
                results.append(result)
    return results


def generate_dataset(
    n_samples: int = 1000,
    output_csv=None,
    workers: Optional[int] = None,
    seed: int = 2026,
) -> pd.DataFrame:
    """
    生成代理模型训练集。

    workers: 进程数, 缺省 min(CPU 核数, 8)。ODE 求解是 CPU 密集型,
             多进程能近线性加速; 但进程过多会被序列化开销吃掉收益。
    """
    ensure_project_dirs()
    out_path = Path(output_csv) if output_csv else SURROGATE_DATASET_CSV
    ensure_dir(out_path)

    n_workers = workers or min(os.cpu_count() or 2, 8)
    logger.info("目标 %d 组有效样本, 使用 %d 进程求解 CRN", n_samples, n_workers)

    # HRT 超界的样本会被丢弃, 因此按需补抽若干轮, 保证最终确实拿到 n_samples 组
    records: List[Dict] = []
    for round_idx in range(MAX_RESAMPLE_ROUNDS):
        need = n_samples - len(records)
        if need <= 0:
            break
        batch_size = int(need * 1.4) + 20
        samples = latin_hypercube(batch_size, PARAM_BOUNDS, seed=seed + round_idx)
        tasks = [(i, samples.iloc[i].to_dict()) for i in range(len(samples))]
        valid = _evaluate_batch(tasks, n_workers)
        records.extend(valid)
        logger.info("第 %d 轮: 抽样 %d 组, 有效 %d 组, 累计 %d/%d",
                    round_idx + 1, batch_size, len(valid), len(records), n_samples)

    if not records:
        raise RuntimeError("全部样本求解失败, 请检查参数边界与 ODE 求解器")
    if len(records) < n_samples:
        logger.warning("补抽 %d 轮后仍只有 %d 组有效样本",
                       MAX_RESAMPLE_ROUNDS, len(records))

    records = records[:n_samples]
    df = pd.DataFrame(records).reset_index(drop=True)
    df["sample_id"] = df.index
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    logger.info("数据集已保存: %s (共 %d 组)", out_path, len(df))
    logger.info("去除率分布: 均值=%.3f 最小=%.3f 最大=%.3f",
                df["final_cod_removal_rate"].mean(),
                df["final_cod_removal_rate"].min(),
                df["final_cod_removal_rate"].max())
    return df


def _parse_args():
    parser = argparse.ArgumentParser(description="LHS + CRN 数据集生成")
    parser.add_argument("-n", "--n-samples", type=int, default=1000)
    parser.add_argument("-w", "--workers", type=int, default=None)
    parser.add_argument("-o", "--out", default=None)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    frame = generate_dataset(n_samples=args.n_samples, output_csv=args.out,
                             workers=args.workers, seed=args.seed)
    print(frame.head(10).to_string(index=False))
