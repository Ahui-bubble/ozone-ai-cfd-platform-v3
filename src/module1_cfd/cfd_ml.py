# -*- coding: utf-8 -*-
"""
模块1 CFD-ML: 按 Wang 2026 SI 协议, 用 150 组 Fluent 结果训练代理模型,
并按用户流量反向搜索最优反应器结构。

正向: (H, D, 床层比, Ql, Qg) -> HRT, N, 持气率, 压降
反向: 固定流量与 k, 扫描结构, CRN 去除率最高者为推荐方案。
化学不进 Fluent, 由模块2 k + 模块3 CRN 计算。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.paths import (
    CFD_150_CSV, CFD_150_XLSX, CFD_ML_BUNDLE, CFD_ML_METRICS, ensure_dir,
    ensure_project_dirs, get_logger,
)

logger = get_logger("cfd_ml")

COLMAP = {
    "案例编号": "case_id",
    "塔高 H (m)": "H_m",
    "直径 D (m)": "D_m",
    "床层比例": "bed_frac",
    "液表观流速 vl (m/h)": "vl_mh",
    "气液比 (G/L)": "glr",
    "床层高度 (m)": "bed_h_m",
    "液流量 Ql (m³/h)": "Ql_m3h",
    "气流量 Qg (m³/h)": "Qg_m3h",
    "平均持气率 αg": "holdup",
    "总压降 ΔP (kPa)": "dp_kpa",
    "停留时间 HRT (s)": "hrt_s",
    "全混流级数 N": "n_cstr",
}

FEATURES = ["H_m", "D_m", "bed_frac", "Ql_m3h", "Qg_m3h"]
TARGETS = ["hrt_s", "n_cstr", "holdup", "dp_kpa"]
TEST_SIZE = 0.20
RANDOM_STATE = 42
CV_FOLDS = 5

# 训练域 (用于反向搜索约束)
H_RANGE = (2.0, 10.0)
D_RANGE = (0.50, 2.00)
BED_CHOICES = (0.0, 0.35, 0.50)
GLR_CHOICES = (4.0, 6.0, 8.0, 10.0, 12.0)
VL_RANGE = (5.0, 20.0)
QL_TRAIN_MAX = 55.0


def ingest_excel(src=None, dest=None) -> pd.DataFrame:
    """把 150 组 xlsx 规范成 CSV。"""
    src = Path(src) if src else CFD_150_XLSX
    dest = Path(dest) if dest else CFD_150_CSV
    if not src.exists():
        raise FileNotFoundError(src)
    raw = pd.read_excel(src)
    rename = {c: COLMAP[c] for c in raw.columns if c in COLMAP}
    df = raw.rename(columns=rename)
    missing = [c for c in list(COLMAP.values()) if c not in df.columns]
    if missing:
        raise ValueError(f"缺列: {missing}")
    df = df.dropna(subset=FEATURES + TARGETS)
    ensure_dir(dest)
    df.to_csv(dest, index=False, encoding="utf-8-sig")
    logger.info("入库 %d 组 -> %s", len(df), dest)
    return df


def load_cfd_table(csv_path=None) -> pd.DataFrame:
    path = Path(csv_path) if csv_path else CFD_150_CSV
    if not path.exists():
        return ingest_excel()
    return pd.read_csv(path)


def _metrics(y_true, y_pred) -> Dict[str, float]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
    }


def _make_searchers(random_state: int):
    """九种模型 + 超参空间。XGB/RF/SVR/ANN 对齐 SI Table S6, 其余为补充对照。"""
    from sklearn.ensemble import (
        ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor,
    )
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.svm import SVR
    from xgboost import XGBRegressor

    xgb = XGBRegressor(
        objective="reg:squarederror", random_state=random_state,
        n_jobs=1, verbosity=0)
    rf = RandomForestRegressor(random_state=random_state, n_jobs=1)
    et = ExtraTreesRegressor(random_state=random_state, n_jobs=1)
    gbm = GradientBoostingRegressor(random_state=random_state)
    svr = SVR()
    knn = KNeighborsRegressor()
    ridge = Ridge()
    gp = GaussianProcessRegressor(
        kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(),
        random_state=random_state, n_restarts_optimizer=1, normalize_y=True)
    ann = MLPRegressor(
        hidden_layer_sizes=(64,), activation="relu", solver="adam",
        max_iter=400, random_state=random_state, early_stopping=True)
    grids = {
        "XGB": (xgb, {
            "n_estimators": [109, 220],
            "max_depth": [4, 7],
            "learning_rate": [0.051, 0.08],
            "reg_alpha": [0.0, 0.253],
            "gamma": [0.0, 0.056],
        }),
        "RF": (rf, {
            "n_estimators": [120, 202, 280],
            "max_depth": [8, 14, 20],
            "min_samples_split": [4, 8, 12],
        }),
        "ET": (et, {
            "n_estimators": [120, 220, 300],
            "max_depth": [8, 14, 20],
            "min_samples_split": [2, 6],
        }),
        "GBM": (gbm, {
            "n_estimators": [100, 200],
            "max_depth": [3, 5],
            "learning_rate": [0.05, 0.1],
        }),
        "SVR": (svr, {
            "C": [1.0, 11.009, 25.0],
            "gamma": [0.05, 0.142, 0.4],
            "epsilon": [0.05, 0.2, 1.102],
        }),
        "KNN": (knn, {
            "n_neighbors": [3, 5, 7, 11],
            "weights": ["uniform", "distance"],
            "p": [1, 2],
        }),
        "Ridge": (ridge, {
            "alpha": [0.1, 1.0, 10.0, 100.0],
        }),
        "GP": (gp, {
            "alpha": [1e-8, 1e-5, 1e-2],
        }),
        "ANN": (ann, {
            "hidden_layer_sizes": [(32,), (64,), (64, 32)],
            "alpha": [1e-4, 1e-3],
            "learning_rate_init": [0.00283, 0.01],
        }),
    }
    return grids


def train_all(csv_path=None, test_size: float = TEST_SIZE,
              random_state: int = RANDOM_STATE) -> Dict:
    """
    80/20 划分, 5 折 CV 搜超参, 九模型对比, 每目标保留测试集 R² 最高者。
    """
    from sklearn.model_selection import GridSearchCV, KFold, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    ensure_project_dirs()
    df = load_cfd_table(csv_path)
    X = df[FEATURES].to_numpy(dtype=float)
    X_train, X_test, idx_train, idx_test = train_test_split(
        X, np.arange(len(df)), test_size=test_size, random_state=random_state)
    logger.info("样本 %d, 训练 %d, 测试 %d", len(df), len(X_train), len(X_test))

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)
    searchers = _make_searchers(random_state)
    report: Dict = {
        "n_samples": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_size": test_size,
        "cv_folds": CV_FOLDS,
        "features": FEATURES,
        "targets": TARGETS,
        "by_target": {},
    }
    best_models: Dict[str, object] = {}

    for target in TARGETS:
        y = df[target].to_numpy(dtype=float)
        y_train, y_test = y[idx_train], y[idx_test]
        rows = []
        winner_name, winner_est, winner_test_r2 = None, None, -1e9
        for name, (est, grid) in searchers.items():
            pipe = Pipeline([("scaler", StandardScaler()), ("model", est)])
            param_grid = {f"model__{k}": v for k, v in grid.items()}
            search = GridSearchCV(
                pipe, param_grid, cv=cv, scoring="r2",
                n_jobs=-1, refit=True)
            try:
                search.fit(X_train, y_train)
            except Exception as e:
                logger.warning("%s | %s 训练失败: %s", target, name, e)
                continue
            pred_tr = search.predict(X_train)
            pred_te = search.predict(X_test)
            m_tr = _metrics(y_train, pred_tr)
            m_te = _metrics(y_test, pred_te)
            rec = {
                "model": name,
                "best_params": search.best_params_,
                "cv_r2": float(search.best_score_),
                "train_r2": m_tr["r2"], "train_rmse": m_tr["rmse"],
                "train_mae": m_tr["mae"], "train_mse": m_tr["mse"],
                "test_r2": m_te["r2"], "test_rmse": m_te["rmse"],
                "test_mae": m_te["mae"], "test_mse": m_te["mse"],
            }
            rows.append(rec)
            logger.info(
                "%s | %s  CV-R²=%.3f  Train-R²=%.3f  Test-R²=%.3f  RMSE=%.4g",
                target, name, rec["cv_r2"], rec["train_r2"],
                rec["test_r2"], rec["test_rmse"])
            if rec["test_r2"] > winner_test_r2:
                winner_test_r2 = rec["test_r2"]
                winner_name = name
                winner_est = search.best_estimator_
        if winner_est is None:
            raise RuntimeError(f"目标 {target} 全部模型失败")
        rows.sort(key=lambda r: -r["test_r2"])
        report["by_target"][target] = {
            "winner": winner_name,
            "models": rows,
        }
        best_models[target] = winner_est
        logger.info("目标 %s 最优: %s (Test R²=%.3f)", target, winner_name, winner_test_r2)

    bundle = {
        "models": best_models,
        "features": FEATURES,
        "targets": TARGETS,
        "metrics": report,
    }
    ensure_dir(CFD_ML_BUNDLE)
    joblib.dump(bundle, CFD_ML_BUNDLE)
    ensure_dir(CFD_ML_METRICS)
    CFD_ML_METRICS.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("保存 %s / %s", CFD_ML_BUNDLE, CFD_ML_METRICS)
    return report


def load_bundle(path=None) -> Dict:
    p = Path(path) if path else CFD_ML_BUNDLE
    if not p.exists():
        raise FileNotFoundError(f"未训练 CFD-ML: {p}")
    return joblib.load(p)


def predict_flowfield(rows: List[Dict], bundle=None) -> pd.DataFrame:
    """批量预测 HRT/N/持气率/压降。"""
    bundle = bundle or load_bundle()
    X = np.array([[float(r[c]) for c in FEATURES] for r in rows], dtype=float)
    out = pd.DataFrame(rows)
    for target in TARGETS:
        pred = bundle["models"][target].predict(X)
        if target == "n_cstr":
            pred = np.clip(pred, 1.0, 25.0)
        elif target == "hrt_s":
            pred = np.clip(pred, 60.0, 20000.0)
        elif target == "holdup":
            pred = np.clip(pred, 0.01, 0.40)
        elif target == "dp_kpa":
            pred = np.clip(pred, 1.0, 250.0)
        out[target] = pred
    return out


def _vl_mh(ql_m3h: float, d_m: float) -> float:
    area = math.pi * (d_m / 2.0) ** 2
    return float(ql_m3h) / max(area, 1e-9)


def _structure_candidates(
    flow_tpd: float, n_units_cap: int = 20,
) -> Tuple[List[Dict], int, float]:
    """按流量生成训练域内的结构候选; 超量则并列拆分。"""
    ql_total = max(float(flow_tpd), 1e-6) / 24.0
    n_units = max(1, int(math.ceil(ql_total / QL_TRAIN_MAX)))
    n_units = min(n_units, n_units_cap)
    ql = ql_total / n_units

    h_grid = np.linspace(H_RANGE[0], H_RANGE[1], 9)
    d_grid = np.linspace(D_RANGE[0], D_RANGE[1], 8)
    cands: List[Dict] = []
    for h in h_grid:
        for d in d_grid:
            vl = _vl_mh(ql, d)
            if vl < VL_RANGE[0] or vl > VL_RANGE[1]:
                continue
            for bed in BED_CHOICES:
                for glr in GLR_CHOICES:
                    cands.append({
                        "H_m": float(h),
                        "D_m": float(d),
                        "bed_frac": float(bed),
                        "Ql_m3h": float(ql),
                        "Qg_m3h": float(ql * glr),
                        "glr": float(glr),
                        "vl_mh": float(vl),
                        "bed_h_m": float(h * bed),
                    })
    if not cands:
        d = min(D_RANGE[1], max(D_RANGE[0], math.sqrt(4.0 * ql / (math.pi * 10.0))))
        for h in h_grid:
            for bed in BED_CHOICES:
                cands.append({
                    "H_m": float(h),
                    "D_m": float(d),
                    "bed_frac": float(bed),
                    "Ql_m3h": float(ql),
                    "Qg_m3h": float(ql * 8.0),
                    "glr": 8.0,
                    "vl_mh": _vl_mh(ql, d),
                    "bed_h_m": float(h * bed),
                })
    return cands, n_units, ql_total


def _geom_hrt_min(geom_vol_m3: float, ql_m3h: float) -> float:
    """设计用 HRT: 几何容积 / 小时流量, 单位 min。"""
    return float(geom_vol_m3) / max(float(ql_m3h), 1e-12) * 60.0


def _annotate_geom(rec: Dict, n_units: int, ql_total: float,
                   flow_tpd: float) -> Dict:
    area = math.pi * (rec["D_m"] / 2.0) ** 2
    geom_vol = area * rec["H_m"]
    hrt_ml_min = float(rec["hrt_s"]) / 60.0
    hrt_min = _geom_hrt_min(geom_vol, rec["Ql_m3h"])
    out = dict(rec)
    out["hrt_ml_min"] = hrt_ml_min
    out["hrt_min"] = hrt_min
    out["geom_vol_m3"] = geom_vol
    out["n_units"] = n_units
    out["ql_total_m3h"] = ql_total
    out["total_geom_vol_m3"] = geom_vol * n_units
    out["flow_tpd"] = float(flow_tpd)
    return out


def recommend_hydraulics(flow_tpd: float, n_units_cap: int = 20) -> Dict:
    """
    不依赖 k: 在训练域内取接近最长 HRT 的结构, 再取容积最小者。
    用于反推达到目标去除率所需的表观 k。
    """
    cands, n_units, ql_total = _structure_candidates(flow_tpd, n_units_cap)
    if not cands:
        raise RuntimeError("水力反向搜索无可行结构, 请检查流量")
    pred = predict_flowfield(cands)
    scored = [_annotate_geom(rec, n_units, ql_total, flow_tpd)
              for rec in pred.to_dict("records")]
    best_hrt = max(x["hrt_min"] for x in scored)
    near = [x for x in scored if x["hrt_min"] >= 0.97 * best_hrt]
    near.sort(key=lambda x: (x["geom_vol_m3"], x["dp_kpa"], -x["hrt_min"]))
    best = near[0]
    best["best_hrt_in_grid"] = best_hrt
    return best


def recommend_reactor(
    flow_tpd: float,
    k1: float,
    k2: float,
    initial_cod: float,
    k_scale: float = 1.0,
    n_units_cap: int = 20,
) -> Dict:
    """
    反向搜索: 流量与 k 固定, 在训练域内扫 H/D/床层/气液比,
    用代理 HRT/N + CRN 选 COD 去除率最高的结构。
    流量超出单塔训练域时拆成并列多座。
    """
    from module3_ml.crn_ode_solver import solve_n_cstr, tanks_in_series_removal

    cands, n_units, ql_total = _structure_candidates(flow_tpd, n_units_cap)
    pred = predict_flowfield(cands)
    scored = []
    for rec in pred.to_dict("records"):
        area = math.pi * (rec["D_m"] / 2.0) ** 2
        geom_vol = area * rec["H_m"]
        hrt_min = _geom_hrt_min(geom_vol, rec["Ql_m3h"])
        hrt_ml_min = float(rec["hrt_s"]) / 60.0
        try:
            sol = solve_n_cstr(
                hrt_min=hrt_min, k1=k1, k2=k2,
                initial_cod=max(initial_cod, 1e-6),
                n_cstr=float(rec["n_cstr"]), k_scale=k_scale)
            removal = float(sol["final_cod_removal_rate"])
        except Exception:
            continue
        k_eff = float(k1) * max(float(k_scale), 1e-9)
        formula_r = tanks_in_series_removal(
            k_eff, hrt_min, float(rec["n_cstr"]))
        score = removal - 0.0015 * max(float(rec["dp_kpa"]) - 90.0, 0.0)
        scored.append({
            **rec,
            "hrt_min": hrt_min,
            "hrt_ml_min": hrt_ml_min,
            "cod_removal": removal,
            "formula_removal": formula_r,
            "geom_vol_m3": geom_vol,
            "score": score,
            "n_units": n_units,
            "ql_total_m3h": ql_total,
        })
    if not scored:
        raise RuntimeError("反向搜索无可行结构, 请检查流量是否过大或过小")
    best_rem = max(x["cod_removal"] for x in scored)
    near = [x for x in scored if x["cod_removal"] >= 0.97 * best_rem]
    near.sort(key=lambda x: (x["geom_vol_m3"], x["dp_kpa"], -x["cod_removal"]))
    best = near[0]
    best["best_removal_in_grid"] = best_rem
    best["total_geom_vol_m3"] = best["geom_vol_m3"] * n_units
    best["flow_tpd"] = float(flow_tpd)
    return best


TARGET_ZH = {
    "hrt_s": "HRT",
    "n_cstr": "N",
    "holdup": "持气率",
    "dp_kpa": "压降",
}


def metrics_table() -> pd.DataFrame:
    if not CFD_ML_METRICS.exists():
        return pd.DataFrame()
    data = json.loads(CFD_ML_METRICS.read_text(encoding="utf-8"))
    rows = []
    for target, block in data.get("by_target", {}).items():
        winner = block.get("winner")
        for m in block.get("models", []):
            def _num(key, nd=3):
                try:
                    return round(float(m.get(key)), nd)
                except (TypeError, ValueError):
                    return None
            rows.append({
                "目标": TARGET_ZH.get(target, target),
                "模型": m.get("model") or "",
                "选用": "是" if m.get("model") == winner else "—",
                "CV_R2": _num("cv_r2"),
                "训练_R2": _num("train_r2"),
                "测试_R2": _num("test_r2"),
                "测试_RMSE": _num("test_rmse", 4),
                "测试_MAE": _num("test_mae", 4),
            })
    out = pd.DataFrame(rows)
    for col in ("CV_R2", "训练_R2", "测试_R2", "测试_RMSE", "测试_MAE"):
        if col in out.columns:
            out[col] = out[col].map(lambda x: "" if x is None else x)
    return out


if __name__ == "__main__":
    ingest_excel()
    train_all()
    demo = recommend_reactor(flow_tpd=500.0, k1=0.071, k2=0.027, initial_cod=500.0)
    logger.info("演示推荐: H=%.2f m D=%.2f m 床层比=%.2f GLR=%.1f "
                "HRT=%.1f min N=%.2f 去除率=%.1f%% 并列=%d",
                demo["H_m"], demo["D_m"], demo["bed_frac"], demo["glr"],
                demo["hrt_min"], demo["n_cstr"], demo["cod_removal"] * 100,
                demo["n_units"])
