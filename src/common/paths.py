# -*- coding: utf-8 -*-
"""
全局路径与日志中枢 (src/common/paths.py)

本文件是项目唯一的路径真相来源。所有模块涉及文件读写时, 必须从这里取路径,
禁止硬编码绝对路径, 禁止把文件生成到项目根目录。

目录树 (由 PROJECT_ROOT 向下推导):
    Ozone_AI_CFD_Platform/
    ├── data/
    │   ├── database/           SQLite(.db) 与生成的 CSV 数据集
    │   ├── raw_literature/     原始文献 PDF
    │   └── extracted_images/   AI 提取的降解曲线图 (.png)
    ├── src/
    │   ├── common/             公共设施 (本文件、LLM 客户端)
    │   ├── module1_cfd/
    │   ├── module2_knowledge/
    │   ├── module3_ml/
    │   └── module4_ui/
    ├── cfd_workspace/
    │   ├── geometry/           .scdocx / .stp / 截图
    │   ├── mesh/               网格文件
    │   └── fluent_results/     .cas / .dat / .csv
    ├── models/weights/         ML 模型权重 (.pth / .pkl)
    ├── logs/                   app.log
    └── requirements.txt
"""

import logging
import os
import sys
from pathlib import Path

# 本文件位于 <root>/src/common/paths.py, 向上三级即项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ---- 数据中枢 ----
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_DIR = DATA_DIR / "database"
RAW_LITERATURE_DIR = DATA_DIR / "raw_literature"
EXTRACTED_IMAGES_DIR = DATA_DIR / "extracted_images"
PAPER_DATA_DIR = PROJECT_ROOT / "paper data"
TECH_LITERATURE_CSV = DATABASE_DIR / "tech_literature_all.csv"
K_FACTOR_RAG_CSV = DATABASE_DIR / "k_factor_rag.csv"
K_FACTOR_BINS_JSON = DATABASE_DIR / "k_factor_bins.json"

# ---- 源码 ----
SRC_DIR = PROJECT_ROOT / "src"
MODULE1_DIR = SRC_DIR / "module1_cfd"
MODULE2_DIR = SRC_DIR / "module2_knowledge"
MODULE3_DIR = SRC_DIR / "module3_ml"
MODULE4_DIR = SRC_DIR / "module4_ui"

# ---- CFD 工作区 ----
CFD_WORKSPACE_DIR = PROJECT_ROOT / "cfd_workspace"
GEOMETRY_DIR = CFD_WORKSPACE_DIR / "geometry"
MESH_DIR = CFD_WORKSPACE_DIR / "mesh"
FLUENT_RESULTS_DIR = CFD_WORKSPACE_DIR / "fluent_results"

# ---- 模型权重与日志 ----
MODELS_DIR = PROJECT_ROOT / "models"
WEIGHTS_DIR = MODELS_DIR / "weights"
LOGS_DIR = PROJECT_ROOT / "logs"

# ---- 常用文件 ----
KINETICS_DB = DATABASE_DIR / "ozonation_database.db"
SURROGATE_DATASET_CSV = DATABASE_DIR / "surrogate_dataset.csv"
DOE_CASES_CSV = DATABASE_DIR / "doe_cases.csv"
CFD_RESULTS_CSV = DATABASE_DIR / "cfd_batch_results.csv"
KINETICS_MLP_WEIGHTS = WEIGHTS_DIR / "kinetics_mlp.pth"
KINETICS_SCALER = WEIGHTS_DIR / "kinetics_scaler.pkl"
XGB_SURROGATE_MODEL = WEIGHTS_DIR / "xgboost_cod_surrogate.pkl"
CFD_150_XLSX = PROJECT_ROOT / "Ozone_Reactor_CFD_150_Cases.xlsx"
CFD_150_CSV = DATABASE_DIR / "cfd_150_cases.csv"
CFD_ML_BUNDLE = WEIGHTS_DIR / "cfd_ml_bundle.pkl"
CFD_ML_METRICS = WEIGHTS_DIR / "cfd_ml_metrics.json"
POLLUTANT_CATALOG_CSV = DATABASE_DIR / "industry_pollutants.csv"
LITERATURE_KINETICS_CSV = DATABASE_DIR / "kinetics_from_literature.csv"
KINETICS_FILLED_CSV = DATABASE_DIR / "kinetics_filled_all10.csv"
LOG_FILE = LOGS_DIR / "app.log"

ALL_DIRS = (
    DATABASE_DIR, RAW_LITERATURE_DIR, EXTRACTED_IMAGES_DIR,
    GEOMETRY_DIR, MESH_DIR, FLUENT_RESULTS_DIR,
    WEIGHTS_DIR, LOGS_DIR,
)


def ensure_dir(path) -> Path:
    """确保目录存在 (幂等), 返回 Path。传入文件路径时创建其父目录。"""
    p = Path(path)
    target = p if (p.suffix == "" and not p.is_file()) else p.parent
    target.mkdir(parents=True, exist_ok=True)
    return p


def ensure_project_dirs() -> None:
    """一次性创建全部标准目录, 供各模块入口调用。"""
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


_LOGGER_CONFIGURED = False


def get_logger(name: str = "ozone_platform") -> logging.Logger:
    """
    返回同时写 logs/app.log 与控制台的 logger。

    所有异常捕获与运行状态信息统一走这里, 避免各模块各写一套 print。
    """
    global _LOGGER_CONFIGURED
    logger = logging.getLogger(name)
    if _LOGGER_CONFIGURED:
        return logger

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S")

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(fmt)

    # Windows 控制台默认 GBK, 遇到 R² / ΔP 等字符会抛 UnicodeEncodeError
    # 并把整条日志吞掉, 因此显式切到 UTF-8 并对无法编码的字符降级处理。
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(file_handler)
    # 独立批处理把 stdout 重定向到文件即可; 在 Cursor 里跑时关掉控制台,
    # 避免 Fluent/Prime 刷屏把 IDE 终端撑爆。
    if os.environ.get("OZONATION_FILE_LOG_ONLY", "").strip() not in ("1", "true", "yes"):
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(fmt)
        root.addHandler(stream_handler)
    _LOGGER_CONFIGURED = True
    return logger


def add_src_to_syspath() -> None:
    """
    把 src/ 加入 sys.path。

    Streamlit 直接运行 src/module4_ui/app.py 时, 包相对导入不可用,
    需要该函数让 `from common.paths import ...` 这类绝对导入生效。
    """
    src = str(SRC_DIR)
    if src not in sys.path:
        sys.path.insert(0, src)
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


if __name__ == "__main__":
    ensure_project_dirs()
    log = get_logger("paths")
    log.info("项目根目录: %s", PROJECT_ROOT)
    for d in ALL_DIRS:
        log.info("已就绪: %s", d.relative_to(PROJECT_ROOT))
    log.info("环境变量 DEEPSEEK_API_KEY %s",
             "已设置" if os.environ.get("DEEPSEEK_API_KEY") else "未设置")
