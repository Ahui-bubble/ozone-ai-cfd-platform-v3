# -*- coding: utf-8 -*-
"""
模块2: 文献知识图谱与本征动力学提取 (knowledge_pipeline.py)

这是一条 Agentic 数据管线, 目标是把散落在文献里的动力学信息变成
可直接喂给 CFD/CRN 的结构化本征动力学常数 k。

三层结构 (OOP):
    PipelineManager      管线总控
      ├── PDFParser      文档与图像切片: 提取正文, 并把降解曲线图落盘
      ├── LLMAnalyzer    LLM 抽取实验工况 JSON + 原文段落 + 臭氧过量判定
      └── CurveFitter    scipy.curve_fit 拟合一级动力学 C_t = C_0·exp(-k·t)
    DatabaseManager      SQLite KineticsData 表建库/入库/高保真集提取
    KineticsPredictor    PyTorch MLP 代理模型, 由工况预测 k

最关键的业务逻辑 (is_ozone_excess):
    True  -> 文献中臭氧连续通入/恒定过量, 气液传质阻力被"淹没",
             拟合出的 k 接近**本征**动力学常数, 属高保真样本, 可直接用于 CFD。
    False -> 臭氧受限, 拟合 k 混入传质影响, 属**表观**动力学,
             必须从训练集中剔除, 否则会把传质阻力二次计入 CFD。

raw_kinetic_text 的保留目的:
    1) RAG 检索: 回答"这个 k 是怎么来的";
    2) 异常回溯: 某条 k 离群时可回看原文核对 LLM 是否抽错。

文件落位 (严格遵守全局目录规范):
    数据库   data/database/ozonation_database.db
    曲线图   data/extracted_images/*.png
    文献 PDF data/raw_literature/*.pdf
    权重     models/weights/kinetics_mlp.pth + kinetics_scaler.pkl
"""

import json
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.llm_client import chat_json
from common.paths import (
    DATABASE_DIR, EXTRACTED_IMAGES_DIR, KINETICS_DB, KINETICS_MLP_WEIGHTS,
    KINETICS_SCALER, RAW_LITERATURE_DIR, ensure_dir, ensure_project_dirs,
    get_logger,
)

logger = get_logger("knowledge_pipeline")

LLM_SYSTEM_PROMPT = """你是催化臭氧氧化反应动力学数据抽取专家。阅读给定的文献正文, 只返回一个合法 JSON, 不要任何解释文字。
JSON 键与含义:
  industry          (str)   废水来源行业, 如 煤化工/印染纺织/医疗制药/农药化工/石油化工
  initial_cod       (float) 初始 COD, mg/L
  ph_value          (float) 反应 pH
  ozone_dosage      (float) 臭氧投加量, mg/L 或 mg/(L·min)
  is_ozone_excess   (bool)  文中臭氧是否为"连续通入/过量恒定"。
                            若实验为连续曝气、臭氧饱和或明确过量, 填 true;
                            若为一次性定量投加、臭氧受限, 填 false。
  raw_kinetic_text  (str)   与反应动力学/降解速率常数相关的原始段落原文
"""


@dataclass
class LiteratureRecord:
    """单篇文献解析后的结构化记录, 对应 KineticsData 表一行。"""
    industry: str
    initial_cod: float
    ph_value: float
    ozone_dosage: float
    is_ozone_excess: bool
    k_value: float
    raw_kinetic_text: str
    doi: str = ""
    fit_r2: float = 0.0
    image_path: str = ""


# =====================================================================
# 模块一之一: 文档与图像切片
# =====================================================================
class PDFParser:
    """
    PDF 解析与降解曲线图落盘。

    真实实现依赖 PyMuPDF (正文) 与 pdfplumber (表格); 两者缺失时自动降级,
    不中断管线。图像部分在 Mock 模式下用 matplotlib 由散点重绘降解曲线,
    等价于"从文献里裁出了这张图", 便于后续 CV 数字化流程复用同一入口。
    """

    def __init__(self, image_dir=None):
        self.image_dir = Path(image_dir) if image_dir else EXTRACTED_IMAGES_DIR
        ensure_dir(self.image_dir)

    def parse(self, pdf_path, mock_payload: Optional[Dict] = None) -> Dict:
        """返回 {text, tables, figure_pages}。mock_payload 用于离线测试注入。"""
        if mock_payload is not None:
            logger.info("(mock) 解析文献: %s", Path(str(pdf_path)).name)
            return mock_payload

        path = Path(pdf_path)
        return {
            "text": self._extract_text(path),
            "tables": self._extract_tables(path),
            "figure_pages": self._figure_pages(path),
        }

    def save_curve_image(self, doi: str, x_time, y_conc) -> str:
        """
        把降解曲线保存为 PNG 到 data/extracted_images/。

        这一步模拟"从 PDF 中提取折线图"的产物, 也是后续 CV 数字化的输入。
        """
        safe = str(doi or "unknown").replace("/", "_").replace(":", "_")
        out_path = self.image_dir / f"degradation_{safe}.png"
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(5, 3.5), dpi=150)
            ax.plot(x_time, y_conc, "o-", color="#1f77b4", linewidth=1.5,
                    markersize=4)
            ax.set_xlabel("time (min)")
            ax.set_ylabel("concentration (mg/L)")
            ax.set_title(f"degradation curve\n{doi}", fontsize=9)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_path)
            plt.close(fig)
            logger.info("降解曲线图已保存: %s", out_path.name)
        except Exception as e:
            # matplotlib 缺失时退化为文本占位, 保证目录结构与流程不断
            logger.warning("绘图不可用 (%s), 写出散点占位文件", e)
            out_path = self.image_dir / f"degradation_{safe}.txt"
            out_path.write_text(
                "\n".join(f"{t},{c}" for t, c in zip(x_time, y_conc)),
                encoding="utf-8")
        return str(out_path)

    @staticmethod
    def _extract_text(path: Path) -> str:
        try:
            import fitz
        except ImportError:
            logger.warning("未安装 pymupdf, 跳过正文提取")
            return ""
        try:
            doc = fitz.open(path)
            text = "\n".join(page.get_text("text") for page in doc)
            doc.close()
            return text
        except Exception as e:
            logger.error("正文提取失败 (%s): %s", path.name, e)
            return ""

    @staticmethod
    def _extract_tables(path: Path) -> List[List]:
        try:
            import pdfplumber
        except ImportError:
            logger.warning("未安装 pdfplumber, 跳过表格提取")
            return []
        tables: List[List] = []
        try:
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    tables.extend(page.extract_tables() or [])
        except Exception as e:
            logger.error("表格提取失败 (%s): %s", path.name, e)
        return tables

    @staticmethod
    def _figure_pages(path: Path) -> List[int]:
        """返回含图像的页码 (1-based), 供曲线数字化定位。"""
        try:
            import fitz
        except ImportError:
            return []
        pages = []
        try:
            doc = fitz.open(path)
            for i, page in enumerate(doc, 1):
                if page.get_images(full=True):
                    pages.append(i)
            doc.close()
        except Exception:
            pass
        return pages


# =====================================================================
# 模块一之二: LLM 逻辑推理
# =====================================================================
class LLMAnalyzer:
    """
    调用大模型把非结构化正文变成结构化工况, 并做臭氧过量判定。

    无 API Key 或调用失败时走关键词兜底解析, 保证离线可跑通。
    """

    def __init__(self, api_key: Optional[str] = None, backend: Optional[str] = None):
        self.api_key = api_key
        self.backend = backend

    def analyze(self, text: str, mock_result: Optional[Dict] = None) -> Dict:
        if mock_result is not None:
            return self._normalize(mock_result)

        resp = chat_json(LLM_SYSTEM_PROMPT, text[:12000],
                         backend=self.backend, api_key=self.api_key)
        if resp.ok and resp.payload:
            logger.info("LLM (%s/%s) 抽取成功", resp.backend, resp.model)
            return self._normalize(resp.payload)

        logger.warning("LLM 不可用 (%s), 使用关键词兜底解析", resp.error)
        return self._normalize(self._keyword_fallback(text))

    @staticmethod
    def _keyword_fallback(text: str) -> Dict:
        """
        无 LLM 时的确定性兜底: 用"连续/过量/饱和"类关键词判定臭氧是否过量。
        精度有限, 仅用于保证管线不中断, 不建议作为训练数据来源。
        """
        low = (text or "").lower()
        excess_kw = ["continuous", "continuously", "excess", "saturated",
                     "constant ozone", "连续通入", "连续曝气", "过量", "恒定"]
        return {
            "industry": "unknown",
            "initial_cod": 500.0,
            "ph_value": 7.0,
            "ozone_dosage": 50.0,
            "is_ozone_excess": any(kw in low for kw in excess_kw),
            "raw_kinetic_text": (text or "")[:500],
        }

    @staticmethod
    def _normalize(d: Dict) -> Dict:
        """字段规整与类型强制, 保证下游拿到的一定是干净数据。"""
        def _f(key, default):
            try:
                return float(d.get(key, default) or default)
            except (TypeError, ValueError):
                return float(default)

        return {
            "industry": (str(d.get("industry") or "unknown").strip() or "unknown"),
            "initial_cod": _f("initial_cod", 0.0),
            "ph_value": _f("ph_value", 7.0),
            "ozone_dosage": _f("ozone_dosage", 0.0),
            "is_ozone_excess": bool(d.get("is_ozone_excess", False)),
            "raw_kinetic_text": str(d.get("raw_kinetic_text") or ""),
        }


# =====================================================================
# 模块一之三: 曲线逆向与拟合
# =====================================================================
class CurveFitter:
    """
    一级动力学拟合: C_t = C_0 · exp(-k·t)。

    催化臭氧氧化在臭氧过量条件下常可用准一级近似, 因此这里直接拟合 k;
    同时返回 R² 作为质量控制指标, 拟合太差的样本不该进训练集。
    """

    @staticmethod
    def first_order(t, c0, k):
        return c0 * np.exp(-k * t)

    def fit(self, x_time, y_conc) -> Tuple[float, float]:
        t = np.asarray(x_time, dtype=float)
        c = np.asarray(y_conc, dtype=float)
        if t.size < 3 or c.size != t.size:
            logger.warning("散点不足 (%d 点), 无法拟合", t.size)
            return 0.0, 0.0

        c0_guess = float(c[0]) if c[0] > 0 else float(np.max(c) or 1.0)
        try:
            popt, _ = curve_fit(
                self.first_order, t, c, p0=[c0_guess, 0.1], maxfev=10000,
                bounds=([0.0, 0.0], [np.inf, np.inf]))
        except Exception as e:
            logger.error("曲线拟合失败: %s", e)
            return 0.0, 0.0

        k = float(popt[1])
        resid = c - self.first_order(t, *popt)
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((c - np.mean(c)) ** 2)) or 1e-12
        return k, 1.0 - ss_res / ss_tot


# =====================================================================
# 模块一总控
# =====================================================================
class PipelineManager:
    """编排 解析 -> LLM 抽取 -> 图像落盘 -> 曲线拟合 -> 结构化记录。"""

    def __init__(self, api_key: Optional[str] = None, backend: Optional[str] = None):
        ensure_project_dirs()
        self.parser = PDFParser()
        self.analyzer = LLMAnalyzer(api_key=api_key, backend=backend)
        self.fitter = CurveFitter()

    def process_mock_paper(self, paper: Dict) -> LiteratureRecord:
        """
        处理一篇 Mock 文献。

        paper 结构:
            {"doi", "pdf_payload": {...}, "llm_result": {...},
             "curve": {"x_time": [...], "y_conc": [...]}}
        """
        doi = paper.get("doi", "")
        parsed = self.parser.parse(f"{doi}.pdf", mock_payload=paper.get("pdf_payload"))
        fields = self.analyzer.analyze(parsed.get("text", ""),
                                       mock_result=paper.get("llm_result"))

        curve = paper.get("curve", {})
        image_path = self.parser.save_curve_image(
            doi, curve.get("x_time", []), curve.get("y_conc", []))
        k, r2 = self.fitter.fit(curve.get("x_time", []), curve.get("y_conc", []))

        record = LiteratureRecord(
            industry=fields["industry"], initial_cod=fields["initial_cod"],
            ph_value=fields["ph_value"], ozone_dosage=fields["ozone_dosage"],
            is_ozone_excess=fields["is_ozone_excess"], k_value=k,
            raw_kinetic_text=fields["raw_kinetic_text"], doi=doi,
            fit_r2=r2, image_path=image_path)
        logger.info("%s: k=%.4f (R²=%.3f), 臭氧过量=%s, 行业=%s",
                    doi or "mock", k, r2, record.is_ozone_excess, record.industry)
        return record

    def run_batch(self, papers: List[Dict]) -> List[LiteratureRecord]:
        return [self.process_mock_paper(p) for p in papers]

    def process_real_pdf(self, pdf_path, doi: str = "") -> Optional[LiteratureRecord]:
        """
        处理一篇真实 PDF。

        表格中若能识别出 时间-浓度 两列则直接拟合 k; 否则 k 置 0 标记待补
        (需 CV 工具数字化折线图后回填)。
        """
        parsed = self.parser.parse(pdf_path)
        if not parsed.get("text"):
            logger.warning("跳过 (无正文): %s", Path(str(pdf_path)).name)
            return None

        fields = self.analyzer.analyze(parsed["text"])
        curve = self._tables_to_curve(parsed.get("tables", []))
        if curve:
            k, r2 = self.fitter.fit(curve["x_time"], curve["y_conc"])
            image_path = self.parser.save_curve_image(
                doi or Path(str(pdf_path)).stem, curve["x_time"], curve["y_conc"])
        else:
            k, r2, image_path = 0.0, 0.0, ""
            logger.warning("%s: 未找到 t-C 数据, k 置 0 待人工/CV 补齐",
                           Path(str(pdf_path)).name)

        return LiteratureRecord(
            industry=fields["industry"], initial_cod=fields["initial_cod"],
            ph_value=fields["ph_value"], ozone_dosage=fields["ozone_dosage"],
            is_ozone_excess=fields["is_ozone_excess"], k_value=k,
            raw_kinetic_text=fields["raw_kinetic_text"], doi=doi,
            fit_r2=r2, image_path=image_path)

    def run_real(self, literature_dir=None) -> List[LiteratureRecord]:
        """扫描 data/raw_literature/ 下全部 PDF 并逐篇解析。"""
        folder = Path(literature_dir) if literature_dir else RAW_LITERATURE_DIR
        ensure_dir(folder)
        pdfs = sorted(folder.glob("*.pdf"))
        logger.info("在 %s 发现 %d 篇 PDF", folder, len(pdfs))
        records = []
        for pdf in pdfs:
            try:
                rec = self.process_real_pdf(pdf, doi=pdf.stem)
                if rec:
                    records.append(rec)
            except Exception as e:
                logger.error("解析 %s 失败: %s", pdf.name, e)
        return records

    @staticmethod
    def _tables_to_curve(tables: List[List]) -> Optional[Dict]:
        """从表格中定位 时间列 与 浓度列, 拼成拟合所需散点。"""
        time_kw = ["time", "min", "(t)", "t/"]
        conc_kw = ["cod", "conc", "c/", "c(t)", "ct"]
        for table in tables:
            if not table or len(table) < 3:
                continue
            header = [str(c or "").lower() for c in table[0]]
            t_idx = next((i for i, h in enumerate(header)
                          if any(k in h for k in time_kw)), None)
            c_idx = next((i for i, h in enumerate(header)
                          if any(k in h for k in conc_kw)), None)
            if t_idx is None or c_idx is None:
                continue
            xs, ys = [], []
            for row in table[1:]:
                try:
                    xs.append(float(str(row[t_idx]).replace(",", "")))
                    ys.append(float(str(row[c_idx]).replace(",", "")))
                except (TypeError, ValueError, IndexError):
                    continue
            if len(xs) >= 3:
                return {"x_time": xs, "y_conc": ys}
        return None


# =====================================================================
# 模块二: 数据库
# =====================================================================
class DatabaseManager:
    """
    SQLite 库 data/database/ozonation_database.db 的 KineticsData 表管理。

    SQLite 没有原生 BOOLEAN, is_ozone_excess 以 0/1 存储,
    读取时统一转回 Python bool。
    """

    TABLE = "KineticsData"

    def __init__(self, db_path=None):
        self.db_path = Path(db_path) if db_path else KINETICS_DB
        ensure_dir(self.db_path)
        self._init_table()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_table(self):
        with self._connect() as conn:
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.TABLE} (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    industry         TEXT    NOT NULL,
                    initial_cod      REAL,
                    ph_value         REAL,
                    ozone_dosage     REAL,
                    is_ozone_excess  INTEGER NOT NULL,
                    k_value          REAL,
                    raw_kinetic_text TEXT,
                    doi              TEXT,
                    fit_r2           REAL,
                    image_path       TEXT,
                    created_at       TEXT
                )
            """)
            conn.commit()
        logger.info("数据库就绪: %s (表 %s)", self.db_path, self.TABLE)

    def insert(self, rec: LiteratureRecord) -> int:
        with self._connect() as conn:
            cur = conn.execute(f"""
                INSERT INTO {self.TABLE}
                (industry, initial_cod, ph_value, ozone_dosage, is_ozone_excess,
                 k_value, raw_kinetic_text, doi, fit_r2, image_path, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """, (rec.industry, rec.initial_cod, rec.ph_value, rec.ozone_dosage,
                  1 if rec.is_ozone_excess else 0, rec.k_value,
                  rec.raw_kinetic_text, rec.doi, rec.fit_r2, rec.image_path,
                  time.strftime("%Y-%m-%d %H:%M:%S")))
            conn.commit()
            return int(cur.lastrowid)

    def insert_many(self, records: List[LiteratureRecord]) -> int:
        count = 0
        for rec in records:
            try:
                self.insert(rec)
                count += 1
            except Exception as e:
                logger.error("入库失败 (doi=%s): %s", rec.doi, e)
        logger.info("成功入库 %d/%d 条", count, len(records))
        return count

    def fetch_all(self) -> List[Dict]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(f"SELECT * FROM {self.TABLE} ORDER BY id").fetchall()
        return [self._row_to_dict(r) for r in rows]

    def fetch_high_fidelity(self, min_r2: float = 0.0) -> List[Dict]:
        """
        提取高保真训练集: 仅 is_ozone_excess = 1 (本征动力学) 且 k>0 的样本。
        表观动力学样本被排除, 避免把气液传质阻力二次计入 CFD。
        """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                f"SELECT industry, initial_cod, ph_value, ozone_dosage, k_value, fit_r2 "
                f"FROM {self.TABLE} "
                f"WHERE is_ozone_excess = 1 AND k_value > 0 AND fit_r2 >= ?",
                (min_r2,)).fetchall()
        data = [dict(r) for r in rows]
        logger.info("高保真样本 (is_ozone_excess=1, R²≥%.2f): %d 条", min_r2, len(data))
        return data

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute(f"SELECT COUNT(*) FROM {self.TABLE}").fetchone()[0])

    @staticmethod
    def _row_to_dict(row) -> Dict:
        d = dict(row)
        if "is_ozone_excess" in d:
            d["is_ozone_excess"] = bool(d["is_ozone_excess"])
        return d


# =====================================================================
# 模块三: PyTorch MLP 代理模型
# =====================================================================
import torch                                   # noqa: E402
import torch.nn as nn                          # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


class KineticsDataset(Dataset):
    """封装标准化后的特征矩阵 X 与目标 k。"""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class MLP(nn.Module):
    """回归 MLP: [industry one-hot | 标准化数值特征] -> k。"""

    def __init__(self, in_dim: int, hidden: Tuple[int, ...] = (64, 32)):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class KineticsPredictor:
    """
    特征工程 (industry One-Hot + 数值 StandardScaler) + 训练 + 持久化 + 推理。

    Scaler 必须与权重一同持久化, 否则推理时标准化口径不一致, 预测值会整体漂移。
    """

    NUM_FEATURES = ["initial_cod", "ph_value", "ozone_dosage"]

    def __init__(self):
        self.model: Optional[MLP] = None
        self.scaler = StandardScaler()
        self.industries: List[str] = []
        self.in_dim = 0
        self.loss_history: List[float] = []

    # ---------- 特征工程 ----------
    def _fit_feature_space(self, data: List[Dict]):
        self.industries = sorted({d["industry"] for d in data})
        self.scaler.fit(self._numeric_matrix(data))
        self.in_dim = len(self.industries) + len(self.NUM_FEATURES)

    def _numeric_matrix(self, data: List[Dict]) -> np.ndarray:
        return np.array([[float(d[f]) for f in self.NUM_FEATURES] for d in data],
                        dtype=float)

    def _one_hot(self, industry: str) -> np.ndarray:
        vec = np.zeros(len(self.industries), dtype=float)
        if industry in self.industries:
            vec[self.industries.index(industry)] = 1.0
        return vec

    def _transform(self, data: List[Dict]) -> np.ndarray:
        scaled = self.scaler.transform(self._numeric_matrix(data))
        one_hot = np.array([self._one_hot(d["industry"]) for d in data], dtype=float)
        return np.hstack([one_hot, scaled])

    # ---------- 训练 ----------
    def train(self, data: List[Dict], epochs: int = 300, batch_size: int = 16,
              lr: float = 1e-3, verbose: bool = True):
        if len(data) < 5:
            raise ValueError(f"训练样本过少 ({len(data)} 条), 至少需要 5 条")

        self._fit_feature_space(data)
        X = self._transform(data)
        y = np.array([float(d["k_value"]) for d in data], dtype=float)

        loader = DataLoader(KineticsDataset(X, y), batch_size=batch_size, shuffle=True)
        self.model = MLP(self.in_dim)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        self.loss_history = []
        self.model.train()
        for epoch in range(1, epochs + 1):
            total = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(xb)
            mse = total / len(X)
            self.loss_history.append(mse)
            if verbose and (epoch % 50 == 0 or epoch == 1):
                logger.info("MLP epoch %4d/%d  MSE=%.6e", epoch, epochs, mse)
        return self.loss_history

    # ---------- 持久化 ----------
    def save(self, weights_path=None, scaler_path=None):
        if self.model is None:
            raise RuntimeError("模型未训练, 无法保存")
        w_path = Path(weights_path) if weights_path else KINETICS_MLP_WEIGHTS
        s_path = Path(scaler_path) if scaler_path else KINETICS_SCALER
        ensure_dir(w_path)
        ensure_dir(s_path)

        torch.save({"state_dict": self.model.state_dict(),
                    "industries": self.industries,
                    "in_dim": self.in_dim,
                    "num_features": self.NUM_FEATURES}, w_path)
        import joblib
        joblib.dump(self.scaler, s_path)
        logger.info("权重已保存: %s", w_path)
        logger.info("特征缩放器已保存: %s", s_path)

    def load(self, weights_path=None, scaler_path=None):
        w_path = Path(weights_path) if weights_path else KINETICS_MLP_WEIGHTS
        s_path = Path(scaler_path) if scaler_path else KINETICS_SCALER
        ckpt = torch.load(w_path, weights_only=False)
        self.industries = ckpt["industries"]
        self.in_dim = ckpt["in_dim"]
        self.model = MLP(self.in_dim)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        import joblib
        self.scaler = joblib.load(s_path)
        logger.info("模型与缩放器已加载: %s", w_path.name)

    # ---------- 推理 ----------
    def predict(self, condition: Dict) -> float:
        """输入 {industry, initial_cod, ph_value, ozone_dosage}, 返回预测 k。"""
        if self.model is None:
            raise RuntimeError("模型未训练或未加载")
        X = self._transform([condition])
        self.model.eval()
        with torch.no_grad():
            k = float(self.model(torch.tensor(X, dtype=torch.float32)).item())
        return max(k, 0.0)


def export_k_for_cfd(k_value: float, condition: Dict, out_path=None) -> str:
    """
    把预测的本征 k 导出为 JSON, 供模块1 CFD / 模块3 CRN 求解器读取,
    形成 "文献 -> 数据库 -> 神经网络 -> 反应求解" 的闭环。
    """
    path = Path(out_path) if out_path else DATABASE_DIR / "kinetics_for_cfd.json"
    ensure_dir(path)
    payload = {
        "k_value": float(k_value),
        "unit": "1/min",
        "condition": condition,
        "source": "MLP surrogate (high-fidelity intrinsic kinetics)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    logger.info("已导出 k=%.5f -> %s", k_value, path)
    return str(path)


# =====================================================================
# 端到端测试
# =====================================================================
def _mock_papers() -> List[Dict]:
    """
    构造 3 篇 Mock 文献, 覆盖本征 (excess=True) 与表观 (excess=False) 两类,
    用于验证高保真筛选逻辑真的把表观样本挡在训练集之外。
    """
    rng = np.random.default_rng(42)

    def decay(c0, k, noise=0.01):
        t = np.linspace(0, 30, 12)
        c = c0 * np.exp(-k * t) + rng.normal(0, noise * c0, size=t.shape)
        return t.tolist(), np.clip(c, 0, None).tolist()

    t1, c1 = decay(800, 0.08)
    t2, c2 = decay(1200, 0.04)
    t3, c3 = decay(1500, 0.06)
    return [
        {
            "doi": "10.1016/j.ozone.2026.1001",
            "pdf_payload": {"text": "Dyeing wastewater treated by catalytic ozonation "
                                    "with continuous excess ozone sparging.",
                            "tables": [], "figure_pages": [3]},
            "llm_result": {"industry": "印染纺织", "initial_cod": 800.0,
                           "ph_value": 7.5, "ozone_dosage": 60.0,
                           "is_ozone_excess": True,
                           "raw_kinetic_text": "COD removal followed pseudo-first-order "
                                               "kinetics under continuous ozone supply."},
            "curve": {"x_time": t1, "y_conc": c1},
        },
        {
            "doi": "10.1016/j.ozone.2026.1002",
            "pdf_payload": {"text": "Pharmaceutical wastewater, limited ozone dosage batch.",
                            "tables": [], "figure_pages": [4]},
            "llm_result": {"industry": "医疗制药", "initial_cod": 1200.0,
                           "ph_value": 6.8, "ozone_dosage": 30.0,
                           "is_ozone_excess": False,
                           "raw_kinetic_text": "Ozone was dosed in a limited batch; the "
                                               "apparent rate constant reflects mass-transfer "
                                               "limitation."},
            "curve": {"x_time": t2, "y_conc": c2},
        },
        {
            "doi": "10.1016/j.ozone.2026.1003",
            "pdf_payload": {"text": "Coal chemical effluent, ozone kept saturated and constant.",
                            "tables": [], "figure_pages": [5]},
            "llm_result": {"industry": "煤化工", "initial_cod": 1500.0,
                           "ph_value": 8.0, "ozone_dosage": 75.0,
                           "is_ozone_excess": True,
                           "raw_kinetic_text": "Under saturated ozone, intrinsic first-order "
                                               "decay of COD was observed."},
            "curve": {"x_time": t3, "y_conc": c3},
        },
    ]


def _virtual_high_fidelity(n: int = 100) -> List[LiteratureRecord]:
    """
    生成 n 条虚拟高保真样本扩充训练集。

    k 由一个隐含"真值函数"生成 (行业基准 × 臭氧投加正相关 × pH 偏离惩罚
    × COD 抑制) 再加噪声, 使 MLP 有可学的规律, 便于验证训练链路。
    """
    base = {"煤化工": 0.055, "印染纺织": 0.080, "医疗制药": 0.050,
            "农药化工": 0.045, "石油化工": 0.060}
    rng = np.random.default_rng(7)
    records = []
    for _ in range(n):
        industry = str(rng.choice(list(base.keys())))
        cod = float(rng.uniform(300, 2000))
        ph = float(rng.uniform(4.0, 10.0))
        dose = float(rng.uniform(20, 120))
        k = (base[industry] * (1 + 0.004 * dose)
             * (1 - 0.02 * abs(ph - 7.5)) * (1 - 0.00015 * cod))
        k = max(k + float(rng.normal(0, 0.003)), 0.001)
        records.append(LiteratureRecord(
            industry=industry, initial_cod=cod, ph_value=ph, ozone_dosage=dose,
            is_ozone_excess=True, k_value=k,
            raw_kinetic_text="(虚拟高保真样本, 用于扩充训练集)",
            doi="virtual", fit_r2=0.99))
    return records


def main():
    """端到端: 建目录 -> 解析 3 篇 Mock 文献 -> 入库 -> 扩样 -> 训练 -> 预测。"""
    ensure_project_dirs()
    logger.info("=" * 64)
    logger.info(" 模块2 端到端测试: 文献管线 -> 数据库 -> MLP 预测")
    logger.info("=" * 64)

    logger.info("[1/6] 运行 Agentic 文献管线 (3 篇 Mock)")
    pipeline = PipelineManager()
    records = pipeline.run_batch(_mock_papers())

    logger.info("[2/6] 解析结果入库 SQLite")
    db = DatabaseManager()
    db.insert_many(records)

    logger.info("[3/6] 生成 100 条虚拟高保真数据入库")
    db.insert_many(_virtual_high_fidelity(100))
    logger.info("当前总记录数: %d", db.count())

    logger.info("[4/6] 提取高保真训练集 (仅本征动力学)")
    train_data = db.fetch_high_fidelity()

    logger.info("[5/6] 训练 PyTorch MLP 并保存权重与缩放器")
    predictor = KineticsPredictor()
    predictor.train(train_data, epochs=300, batch_size=16, lr=1e-3)
    predictor.save()

    logger.info("[6/6] 加载模型对全新工况推理")
    loaded = KineticsPredictor()
    loaded.load()
    condition = {"industry": "印染纺织", "initial_cod": 950.0,
                 "ph_value": 7.2, "ozone_dosage": 70.0}
    k_pred = loaded.predict(condition)
    logger.info("新工况 %s", condition)
    logger.info(">>> 预测本征动力学常数 k = %.5f 1/min", k_pred)

    export_k_for_cfd(k_pred, condition)
    logger.info("闭环完成: 模块1/模块3 可读取该 JSON 作为反应速率常数。")


if __name__ == "__main__":
    if "--real" in sys.argv:
        ensure_project_dirs()
        mgr = PipelineManager()
        real_records = mgr.run_real()
        DatabaseManager().insert_many([r for r in real_records if r.k_value > 0])
    else:
        main()
