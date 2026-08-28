# -*- coding: utf-8 -*-
"""
模块3 之三: 代理模型训练 (surrogate_ml_trainer.py)

职责:
    读取 data/database/surrogate_dataset.csv, 训练 XGBoost 回归模型预测
    final_cod_removal_rate, 打印 R²/RMSE/MAE, 并把模型 joblib 保存到
    models/weights/xgboost_cod_surrogate.pkl。

代理模型的意义:
    ODE 求解一个工况约毫秒级, 但 UI 上做参数扫描/优化需要成千上万次评估。
    XGBoost 训练一次后推理是微秒级, 且能直接给出特征重要性,
    让"哪个参数最影响去除率"这种工程问题有量化答案。
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import (
    SURROGATE_DATASET_CSV, WEIGHTS_DIR, XGB_SURROGATE_MODEL, ensure_dir,
    ensure_project_dirs, get_logger,
)

logger = get_logger("surrogate_ml_trainer")

# 与 dataset_generator 的特征空间保持一致; hrt_min 是 V/Q 的衍生量,
# 显式纳入可以让树模型少走弯路 (无需自己从 V 和 Q 里学出比值关系)
FEATURE_COLUMNS = ["reactor_volume", "flow_rate", "initial_cod",
                   "k1", "k2", "hrt_min", "n_cstr"]
TARGET_COLUMN = "final_cod_removal_rate"
METRICS_JSON = WEIGHTS_DIR / "xgboost_cod_surrogate_metrics.json"


def load_dataset(csv_path=None) -> pd.DataFrame:
    """载入数据集并校验必需列。"""
    path = Path(csv_path) if csv_path else SURROGATE_DATASET_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"未找到数据集: {path}\n请先运行 python src/module3_ml/dataset_generator.py")
    df = pd.read_csv(path)
    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"数据集缺少列: {missing}")
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    logger.info("载入数据集 %s: %d 行 × %d 特征",
                path.name, len(df), len(FEATURE_COLUMNS))
    return df


def train_surrogate(
    csv_path=None,
    model_path=None,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 600,
    max_depth: int = 6,
    learning_rate: float = 0.05,
) -> Dict:
    """
    训练 XGBoost 代理模型并保存。

    返回:
        dict: 评估指标 + 特征重要性 + 模型路径
    """
    ensure_project_dirs()
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from xgboost import XGBRegressor

    df = load_dataset(csv_path)
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df[TARGET_COLUMN].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state)
    logger.info("训练集 %d 条, 测试集 %d 条", len(X_train), len(X_test))

    model = XGBRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        learning_rate=learning_rate, subsample=0.9, colsample_bytree=0.9,
        reg_lambda=1.0, objective="reg:squarederror",
        random_state=random_state, n_jobs=-1)
    model.fit(X_train, y_train)

    metrics = {}
    for name, (Xs, ys) in (("train", (X_train, y_train)),
                           ("test", (X_test, y_test))):
        pred = model.predict(Xs)
        metrics[f"{name}_r2"] = float(r2_score(ys, pred))
        metrics[f"{name}_rmse"] = float(np.sqrt(mean_squared_error(ys, pred)))
        metrics[f"{name}_mae"] = float(mean_absolute_error(ys, pred))

    logger.info("训练集: R²=%.4f  RMSE=%.5f  MAE=%.5f",
                metrics["train_r2"], metrics["train_rmse"], metrics["train_mae"])
    logger.info("测试集: R²=%.4f  RMSE=%.5f  MAE=%.5f",
                metrics["test_r2"], metrics["test_rmse"], metrics["test_mae"])

    importance = dict(sorted(
        zip(FEATURE_COLUMNS, (float(v) for v in model.feature_importances_)),
        key=lambda kv: -kv[1]))
    logger.info("特征重要性 (降序): %s",
                ", ".join(f"{k}={v:.3f}" for k, v in importance.items()))

    out_path = Path(model_path) if model_path else XGB_SURROGATE_MODEL
    ensure_dir(out_path)
    # 一并存下特征顺序, 避免推理时列顺序错位导致预测悄悄跑偏
    joblib.dump({"model": model, "feature_columns": FEATURE_COLUMNS,
                 "target": TARGET_COLUMN, "metrics": metrics}, out_path)
    logger.info("模型已保存: %s", out_path)

    ensure_dir(METRICS_JSON)
    METRICS_JSON.write_text(
        json.dumps({"metrics": metrics, "feature_importance": importance,
                    "n_samples": len(df)}, ensure_ascii=False, indent=2),
        encoding="utf-8")

    result = dict(metrics)
    result["feature_importance"] = importance
    result["model_path"] = str(out_path)
    return result


def load_surrogate(model_path=None):
    """加载已训练的代理模型包 (含特征顺序)。"""
    path = Path(model_path) if model_path else XGB_SURROGATE_MODEL
    if not path.exists():
        raise FileNotFoundError(
            f"未找到模型: {path}\n请先运行 python src/module3_ml/surrogate_ml_trainer.py")
    return joblib.load(path)


def predict_removal(conditions: List[Dict], model_path=None) -> np.ndarray:
    """
    批量预测 COD 去除率。

    conditions 中缺 hrt_min 时自动由 reactor_volume / flow_rate 补齐,
    这样 UI 侧只需给几何与流量即可调用。
    """
    bundle = load_surrogate(model_path)
    columns = bundle["feature_columns"]
    rows = []
    for cond in conditions:
        item = dict(cond)
        if "hrt_min" not in item:
            item["hrt_min"] = item["reactor_volume"] / item["flow_rate"] * 60.0
        rows.append([float(item[c]) for c in columns])
    pred = bundle["model"].predict(np.asarray(rows, dtype=float))
    return np.clip(pred, 0.0, 1.0)


def _parse_args():
    parser = argparse.ArgumentParser(description="XGBoost 代理模型训练")
    parser.add_argument("--data", default=None, help="数据集 CSV 路径")
    parser.add_argument("--out", default=None, help="模型输出路径")
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    report = train_surrogate(csv_path=args.data, model_path=args.out,
                             test_size=args.test_size)

    # 推理演示: 一个全新工况
    demo = {"reactor_volume": 6.0, "flow_rate": 8.0, "initial_cod": 900.0,
            "k1": 0.09, "k2": 0.04}
    rate = float(predict_removal([demo], model_path=args.out)[0])
    logger.info("推理演示 工况=%s", demo)
    logger.info(">>> 预测 COD 去除率 = %.2f%% (HRT=%.1f min)",
                rate * 100, demo["reactor_volume"] / demo["flow_rate"] * 60.0)

    # 与 ODE 真解对照, 校验代理模型是否可信
    from module3_ml.crn_ode_solver import solve_from_cfd
    truth = solve_from_cfd(demo["reactor_volume"], demo["flow_rate"],
                           demo["initial_cod"], demo["k1"], demo["k2"])
    logger.info(">>> ODE 真解 = %.2f%%, 代理模型偏差 = %.2f 个百分点",
                truth["final_cod_removal_rate"] * 100,
                abs(rate - truth["final_cod_removal_rate"]) * 100)
