# -*- coding: utf-8 -*-
"""
模块4: 用户交互界面与 LLM 报告统筹 (app.py)

启动:
    streamlit run src/module4_ui/app.py

功能:
    1. 侧边栏: 行业(煤化工/医疗) -> COD -> 可选污染物明细 -> 处理水量
    2. 未填明细时按该行业最典型 5 种分摊 COD; 明细不足时按伴生物补全
    3. 可选调用模块3 XGBoost 代理模型给出去除率预估
    4. 按固定模板拼装 Prompt, 经 RAG 检索后交 LLM 生成设计与经济性评估报告

LLM 后端为 DeepSeek (环境变量 DEEPSEEK_API_KEY), 未配置 Key 时自动使用
mock_llm_call 生成结构一致的示例报告, 保证界面在离线环境也能完整演示。
"""

import re
import sys
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from common.llm_client import backend_status, chat
from common.paths import XGB_SURROGATE_MODEL, ensure_project_dirs, get_logger
from module1_cfd.cfd_ml import metrics_table, recommend_reactor
from module2_knowledge.k_factor_rag import search_k_rag
from module2_knowledge.k_inverse_search import inverse_search_k
from module3_ml.crn_ode_solver import solve_n_cstr
from module3_ml.k_enhancement import (
    BUBBLE_OPTIONS, CATALYST_OPTIONS, PACKING_OPTIONS, enhance_k, mean_base_k,
)
from module4_ui.water_quality import (
    POLLUTANT_ZH, SOURCE_LABEL, UI_INDUSTRIES, names_for, resolve_pollutants,
)

logger = get_logger("module4_ui")
ensure_project_dirs()
st.set_page_config(
    page_title="臭氧氧化自动化设计平台",
    page_icon="O",
    layout="wide",
)

# =====================================================================
# 需求2: 固定 LLM Prompt 模板 (原文保留, 不可精简)
# =====================================================================
LLM_PROMPT_TEMPLATE = """你是一位资深的环境工程与物理化学专家。请根据以下用户提供的水质工况，以及检索到的知识库(RAG)信息，生成一份专业的《催化臭氧氧化反应器设计与经济性评估报告》。

【用户输入工况】
- 行业领域：{industry}
- 处理水量：{flow_rate} t/day
- 综合等效初始 COD：{total_cod} mg/L
- 具体污染物及浓度：{pollutant_details}

【强化技术条件与 k 倍率】
- 催化剂类型：{catalyst_label}
- 颗粒与堆积：{packing_label}
- 气泡大小：{bubble_label}
- {k_formula}
- 基准 k1={k1_base} 1/min, k2={k2_base} 1/min；强化后 k1_eff={k1_eff} 1/min, k2_eff={k2_eff} 1/min
- 模块3 CRN 预估 COD 去除率：{crn_removal}
- 用户目标 COD 去除率：{target_removal_pct}%
- 按流量水力反推所需 k1={k1_required} 1/min, k2={k2_required} 1/min（强化后 k1_eff={k1_eff_required} 1/min）
- 母体表最接近匹配：{k_match_note}

【CFD-ML 反向搜索得到的推荐反应器】
- 并列座数：{n_units}
- 单座塔高：{rec_H} m；直径：{rec_D} m；床层比：{rec_bed}；床层高：{rec_bed_h} m
- 单座液量：{rec_Ql} m³/h；气液比：{rec_glr}；气量：{rec_Qg} m³/h
- 预测 HRT：{rec_hrt} min；等效串联釜数 N：{rec_N}
- 预测持气率：{rec_holdup}；压降：{rec_dp} kPa
- 几何容积（合计）：{rec_vol} m³
请把上述结构作为第 2 节设计方案的主推荐，不要另写一套无依据的尺寸。

【知识库检索参考信息 (RAG Context)】
{rag_context}

【经济性分析基准单价 (必须基于此参数进行吨水成本估算)】
1. 电费基准：0.7 元/kWh (主要用于计算水泵、气液混合泵、臭氧发生器及冷却系统能耗)。
2. 氧源基准 (液氧)：1.0 元/kg。
3. 催化剂基准：单价 80,000 元/吨，设计使用寿命 3 年 (每年按 330 天运行计算折旧分摊)。

【报告输出要求】
请严格按照以下结构输出报告，语气需严谨专业，计算过程需合理且符合工程逻辑：
1. **水质特性与降解难点**。
2. **反应器与操作条件设计** (包含臭氧投加量预估、HRT、催化剂床层设计)。
3. **预期降解效能** (结合RAG上下文给出预估去除率)。
4. **经济性与吨水成本计算明细**：
   - 电费耗算 (元/m³)
   - 氧源消耗算 (元/m³)
   - 催化剂折旧分摊 (元/m³)
   - 综合吨水运行成本 (元/m³)
不要在报告中写编制单位、落款机构或日期。
不要写 k 值来源（文献或类比），不要写是否覆盖。
公式一律用纯文本，下标直接连写（如 Vb、ρb、k1），上标用 ² ³，禁止 HTML 标签（如 sub、sup）。
"""

# 经济基准单价 (与 Prompt 模板中的强制基准保持一致)
ELEC_PRICE = 0.7            # 元/kWh
LOX_PRICE = 1.0             # 元/kg 液氧
CATALYST_PRICE = 80000.0    # 元/吨
CATALYST_LIFE_YEARS = 3
OPERATING_DAYS_PER_YEAR = 330


# =====================================================================
# 需求4: Mock RAG 与 Mock LLM
# =====================================================================
def mock_rag_search(industry: str, pollutants: List[Dict], total_cod: float) -> str:
    """
    模拟向量库检索: 按行业返回该领域催化臭氧氧化的关键文献结论。

    真实实现应查询模块2 落库的 KineticsData.raw_kinetic_text 与报告向量库,
    这里返回结构一致的占位文本, 保证 Prompt 拼装链路可完整验证。
    """
    knowledge = {
        "煤化工": [
            "煤化工废水含酚类与杂环氮化物, 芳环稳定, 单纯臭氧化去除率通常低于 40%;",
            "Mn-Ce/Al2O3 负载型催化剂可将苯酚一级速率常数由 0.03 提升至 0.09 1/min;",
            "推荐 pH 8~9 弱碱性条件促进羟基自由基链式反应。",
        ],
        "电镀与金属表面处理": [
            "电镀废水含氰、络合剂与添加剂, 需先破络再氧化;",
            "氰化物可被臭氧较快氧化, EDTA 等螯合物矿化较慢;",
            "注意重金属与臭氧/催化剂的竞争吸附。",
        ],
        "化工与制药": [
            "化工制药废水成分复杂, 氯酚与硝基芳烃较惰;",
            "催化臭氧可提高开环与脱氯效率;",
            "建议分段氧化控制副产物。",
        ],
        "印染纺织": [
            "染料废水色度高, 偶氮键对臭氧敏感, 脱色快但矿化慢;",
            "微纳米气泡可将气液传质系数 kLa 提升 2~3 倍, 臭氧利用率可达 85% 以上;",
            "建议臭氧投加比 O3:COD 取 1.2~1.8。",
        ],
        "造纸": [
            "造纸废水木质素与氯酚类是矿化瓶颈;",
            "臭氧对色度去除明显, TOC 去除依赖 ·OH;",
            "注意 AOX 与氯仿等卤代副产物。",
        ],
        "制革": [
            "制革废水含硫化物、酚类与铬盐;",
            "硫化物可被臭氧快速氧化, 单宁与蛋白碎片需催化矿化;",
            "铬盐本身几乎不贡献 COD。",
        ],
        "食品加工": [
            "食品加工废水可生化性较好, 但酚类、生物胺与残留农药需深度处理;",
            "糖类与蛋白臭氧开环较快, 小分子酸靠 ·OH;",
            "土臭素等嗅味物质可用催化臭氧去除。",
        ],
        "冶金(钢铁)": [
            "焦化/冶金废水含酚、氰、硫氰与多环芳烃;",
            "酚氰较易臭氧氧化, PAH 与杂环需更长 HRT;",
            "氨氮对 COD 贡献低, 不是臭氧主目标。",
        ],
        "电子与半导体": [
            "电子废水含 TMAH、有机溶剂、EDTA 与 PFAS;",
            "醇酮类可氧化, PFOS/PFOA 极惰、矿化困难;",
            "金属离子不计入有机 COD。",
        ],
        "农药化工": [
            "阿特拉津等三嗪类农药对羟基自由基速率常数约 3×10^9 M⁻¹s⁻¹;",
            "含氯有机物需注意溴酸盐副产物风险, 建议控制臭氧余量;",
            "催化剂优选 Fe3O4 磁性载体, 便于磁分离回收。",
        ],
        "医疗": [
            "抗生素类废水存在生物抑制性, 需先经臭氧氧化开环再接生化;",
            "四环素在催化臭氧体系下 30 min 可降解 90% 以上, 但 COD 去除仅 50%~60%;",
            "推荐两级串联 + 中间产物回流以提高矿化度。",
        ],
        "农药化工": [
            "阿特拉津等三嗪类农药对羟基自由基速率常数约 3×10^9 M⁻¹s⁻¹;",
            "含氯有机物需注意溴酸盐副产物风险, 建议控制臭氧余量;",
            "催化剂优选 Fe3O4 磁性载体, 便于磁分离回收。",
        ],
    }
    lines = knowledge.get(industry, ["暂无该行业专属文献, 按通用催化臭氧氧化经验处理。"])
    pollutant_names = ", ".join(p["name"] for p in pollutants)
    header = (f"[检索命中 {len(lines)} 条] 行业={industry}, "
              f"目标污染物={pollutant_names}, 等效 COD={total_cod:.1f} mg/L")
    return header + "\n" + "\n".join(f"- {line}" for line in lines)


def mock_llm_call(prompt: str, context: Dict) -> str:
    """
    离线兜底报告生成器。

    经济核算完全按 Prompt 模板中的强制基准 (0.7 元/kWh、1.0 元/kg 液氧、
    8 万元/吨催化剂 3 年寿命) 用确定性公式算出, 数字可复核。
    """
    econ = estimate_economics(context["flow_rate"], context["total_cod"])
    details = "\n".join(
        f"| {p['name']} | {p['concentration']:.1f} | {p['thod']:.2f} | "
        f"{p['concentration'] * p['thod']:.1f} |" for p in context["pollutants"])

    return f"""> 当前未配置 DeepSeek API Key, 以下为**本地确定性核算**生成的示例报告, 结构与 LLM 输出一致。

# 催化臭氧氧化反应器设计与经济性评估报告

## 1. 水质特性与降解难点

本项目属 **{context['industry']}** 行业废水, 处理规模 {context['flow_rate']:.0f} t/day,
综合等效初始 COD **{context['total_cod']:.1f} mg/L**。污染物构成如下:

| 污染物 | 浓度 (mg/L) | ThOD 系数 | COD 贡献 (mg/L) |
| --- | --- | --- | --- |
{details}

该类废水的核心难点在于目标污染物多为芳香/杂环结构, 单纯分子臭氧对其亲电进攻选择性强、
矿化能力弱, 必须依靠催化剂将 O₃ 分解为羟基自由基 (·OH) 才能实现深度氧化。

## 2. 反应器与操作条件设计

- 臭氧投加量: 按去除 COD **{econ['removed_cod']:.0f} mg/L** (设计去除率 {econ['design_removal'] * 100:.0f}%)
  与 O₃:ΔCOD 质量比 1.5 估算, 需 **{econ['o3_kg_per_day']:.1f} kg O₃/day**
- 水力停留时间 HRT: 建议 **{econ['hrt_min']:.0f} min**, 对应有效容积 **{econ['volume_m3']:.1f} m³**
- 反应器构型: 立式鼓泡塔, 高径比 5:1, 底部微纳米气泡曝气盘布气
- 催化剂床层: 上部固定床, 床层高度取塔高 30%, 装填量约 **{econ['catalyst_ton']:.2f} 吨**

## 3. 预期降解效能

结合 RAG 上下文中同类废水的动力学数据, 在上述 HRT 与催化条件下,
按 k_eff = k_base × f_催化剂 × f_堆积 × f_气泡 计算,
预期 COD 去除率 **{context['expected_removal']}**, 臭氧利用率可达 80% 以上。
强化条件: {context.get('catalyst_label', '')} / {context.get('packing_label', '')} / {context.get('bubble_label', '')}。

## 4. 经济性与吨水成本计算明细

| 成本项 | 计算依据 | 单价 | 吨水成本 (元/m³) |
| --- | --- | --- | --- |
| 电费 | {econ['kwh_per_m3']:.3f} kWh/m³ | 0.7 元/kWh | {econ['elec_cost']:.3f} |
| 氧源 (液氧) | {econ['lox_kg_per_m3']:.3f} kg/m³ | 1.0 元/kg | {econ['lox_cost']:.3f} |
| 催化剂折旧 | {econ['catalyst_ton']:.2f} 吨 / 3 年 / 330 天 | 80000 元/吨 | {econ['catalyst_cost']:.3f} |
| **合计** | | | **{econ['total_cost']:.3f}** |

综合吨水运行成本约 **{econ['total_cost']:.2f} 元/m³**, 其中臭氧制备相关能耗与氧源占比最高,
优化方向为提高臭氧传质效率 (微纳米气泡) 以降低单位 COD 的臭氧投加量。
"""


DESIGN_REMOVAL = 0.65       # 设计 COD 去除率, 用于反推臭氧需求
O3_TO_COD_RATIO = 1.5       # O3 : 去除的 COD 质量比
O3_ENERGY = 10.0            # kWh/kg O3, 液氧源中型臭氧发生器常见值
O3_YIELD_FROM_LOX = 0.10    # 臭氧发生器出口臭氧质量分数
PUMP_ENERGY_PER_M3 = 0.15   # kWh/m³, 水泵 + 气液混合泵


def estimate_economics(flow_rate_tpd: float, total_cod: float,
                       design_removal: float = DESIGN_REMOVAL,
                       hrt_min: float = 40.0,
                       volume_m3: Optional[float] = None,
                       bed_frac: float = 0.30) -> Dict:
    """
    按 Prompt 强制基准做确定性经济核算。

    臭氧需求按**被去除的** COD 计 (ΔCOD × O3:COD 比), 而非全部进水 COD;
    后者会把未参与反应的那部分负荷也算进臭氧账里, 使吨水成本虚高一倍以上。
    """
    flow_m3d = max(flow_rate_tpd, 1e-6)
    removed_cod = total_cod * design_removal
    o3_kg_per_day = removed_cod * flow_m3d * O3_TO_COD_RATIO / 1000.0

    kwh_per_m3 = o3_kg_per_day * O3_ENERGY / flow_m3d + PUMP_ENERGY_PER_M3
    elec_cost = kwh_per_m3 * ELEC_PRICE

    lox_kg_per_m3 = o3_kg_per_day / O3_YIELD_FROM_LOX / flow_m3d
    lox_cost = lox_kg_per_m3 * LOX_PRICE

    # 容积优先用 CFD-ML 推荐几何; 否则按 HRT 反算
    if volume_m3 is None:
        volume_m3 = flow_m3d / 1440.0 * hrt_min
    bed = min(max(float(bed_frac), 0.0), 0.8)
    catalyst_ton = volume_m3 * bed * 1.1
    annual_depreciation = catalyst_ton * CATALYST_PRICE / CATALYST_LIFE_YEARS
    catalyst_cost = annual_depreciation / (OPERATING_DAYS_PER_YEAR * flow_m3d)

    return {
        "design_removal": design_removal,
        "removed_cod": removed_cod,
        "o3_kg_per_day": o3_kg_per_day,
        "kwh_per_m3": kwh_per_m3,
        "elec_cost": elec_cost,
        "lox_kg_per_m3": lox_kg_per_m3,
        "lox_cost": lox_cost,
        "hrt_min": hrt_min,
        "volume_m3": volume_m3,
        "catalyst_ton": catalyst_ton,
        "catalyst_cost": catalyst_cost,
        "total_cost": elec_cost + lox_cost + catalyst_cost,
    }


def _empty_rec_fields() -> Dict[str, str]:
    na = "暂无"
    return {
        "n_units": na, "rec_H": na, "rec_D": na, "rec_bed": na, "rec_bed_h": na,
        "rec_Ql": na, "rec_glr": na, "rec_Qg": na, "rec_hrt": na, "rec_N": na,
        "rec_holdup": na, "rec_dp": na, "rec_vol": na,
    }


def rec_prompt_fields(rec: Optional[Dict]) -> Dict[str, str]:
    if not rec:
        return _empty_rec_fields()
    return {
        "n_units": str(int(rec["n_units"])),
        "rec_H": f"{rec['H_m']:.2f}",
        "rec_D": f"{rec['D_m']:.2f}",
        "rec_bed": f"{rec['bed_frac']:.2f}",
        "rec_bed_h": f"{rec['bed_h_m']:.2f}",
        "rec_Ql": f"{rec['Ql_m3h']:.2f}",
        "rec_glr": f"{rec['glr']:.1f}",
        "rec_Qg": f"{rec['Qg_m3h']:.1f}",
        "rec_hrt": f"{rec['hrt_min']:.1f}",
        "rec_N": f"{rec['n_cstr']:.2f}",
        "rec_holdup": f"{rec['holdup']:.3f}",
        "rec_dp": f"{rec['dp_kpa']:.1f}",
        "rec_vol": f"{rec['total_geom_vol_m3']:.2f}",
    }


@st.cache_data(show_spinner=False)
def cached_recommend(flow_tpd: float, k1: float, k2: float, cod: float,
                     k_scale: float) -> Optional[Dict]:
    try:
        return recommend_reactor(
            flow_tpd=flow_tpd, k1=k1, k2=k2,
            initial_cod=cod, k_scale=k_scale)
    except Exception as e:
        logger.warning("反向搜索失败: %s", e)
        return None


@st.cache_data(show_spinner=False)
def cached_inverse_k(flow_tpd: float, cod: float, target_removal: float,
                     industry_id: str, ens: Tuple[str, ...],
                     k_scale: float) -> Optional[Dict]:
    try:
        return inverse_search_k(
            flow_tpd=flow_tpd, initial_cod=cod,
            target_removal=target_removal, industry_id=industry_id,
            pollutants=[{"en": e} for e in ens], k_scale=k_scale)
    except Exception as e:
        logger.warning("k 反向搜索失败: %s", e)
        return None


def _pollutant_zh(en: str) -> str:
    return POLLUTANT_ZH.get(en, en)


def inverse_prompt_fields(inv: Optional[Dict],
                          target_pct: float) -> Dict[str, str]:
    empty = {
        "target_removal_pct": f"{target_pct:.0f}",
        "k1_required": "—",
        "k2_required": "—",
        "k1_eff_required": "—",
        "k_match_note": "未计算",
    }
    if not inv:
        return empty
    matches = inv.get("matches") or []
    top = matches[:3]
    match_txt = "; ".join(
        f"{m['industry_zh']} {_pollutant_zh(m['pollutant'])} "
        f"k1={m['k1']:.4f} (相对误差 {m['rel_err']*100:.1f}%)"
        for m in top) or "无"
    return {
        "target_removal_pct": f"{target_pct:.0f}",
        "k1_required": f"{inv['k1_required']:.4f}",
        "k2_required": f"{inv['k2_required']:.4f}",
        "k1_eff_required": f"{inv['k1_eff_required']:.4f}",
        "k_match_note": match_txt,
    }


def predict_with_surrogate(flow_rate_tpd: float, total_cod: float,
                           k_scale: float = 1.0, k1: float = 0.09,
                           k2: float = 0.04) -> str:
    """
    优先用模块3 CRN (含技术倍率) 给出去除率; 失败再试 XGBoost。
    """
    try:
        econ = estimate_economics(flow_rate_tpd, total_cod)
        sol = solve_n_cstr(
            hrt_min=econ["hrt_min"], k1=k1, k2=k2,
            initial_cod=max(total_cod, 1e-6), n_cstr=3, k_scale=k_scale)
        pct = sol["final_cod_removal_rate"] * 100.0
        return (f"{pct:.1f}% (模块3 CRN, k_scale={k_scale:.3f}, "
                f"k1_eff={sol['k1']:.4f} 1/min)")
    except Exception as e:
        logger.warning("CRN 预测失败: %s", e)
    if not Path(XGB_SURROGATE_MODEL).exists():
        return "60% ~ 75% (代理模型未训练, 按同类工程经验给出区间)"
    try:
        from module3_ml.surrogate_ml_trainer import predict_removal
        econ = estimate_economics(flow_rate_tpd, total_cod)
        flow_m3h = flow_rate_tpd / 24.0
        rate = float(predict_removal([{
            "reactor_volume": econ["volume_m3"],
            "flow_rate": max(flow_m3h, 1e-6),
            "initial_cod": total_cod,
            "k1": k1 * k_scale, "k2": k2 * k_scale,
        }])[0])
        return f"{rate * 100:.1f}% (模块3 XGBoost 代理模型预测)"
    except Exception as e:
        logger.warning("代理模型预测失败: %s", e)
        return "60% ~ 75% (代理模型调用失败, 按经验区间给出)"


_SUP_MAP = str.maketrans("0123456789+-=n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼ⁿ")
_SUB_MAP = str.maketrans("0123456789aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ")


def _unwrap_script(match: re.Match) -> str:
    inner = re.sub(r"<[^>]+>", "", match.group(2) or "").strip()
    if match.group(1).lower() == "sup":
        return inner.translate(_SUP_MAP)
    return inner.translate(_SUB_MAP)


def sanitize_report(text: str) -> str:
    """去掉落款, 并把 HTML 上下标转成可显示的纯文本。"""
    out = []
    for line in text.splitlines():
        s = line.strip()
        if "编制单位" in s:
            continue
        if "环境工程与高级氧化技术研究中心" in s:
            continue
        if re.search(r"日期\s*[：:].*2024\s*年\s*6\s*月", s):
            continue
        out.append(line)
    text = "\n".join(out)
    text = (text.replace("&times;", "×").replace("&rho;", "ρ")
            .replace("&Delta;", "Δ").replace("&delta;", "δ")
            .replace("&nbsp;", " ").replace("&sup3;", "³")
            .replace("&sup2;", "²").replace("&minus;", "−"))
    text = re.sub(r"<(sup|sub)>(.*?)</\1>", _unwrap_script, text,
                  flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</?(?:p|div|span|em|strong|b|i|font)[^>]*>", "",
                  text, flags=re.IGNORECASE)
    text = re.sub(r"</?(?:sub|sup)[^>]*>", "", text, flags=re.IGNORECASE)
    return text.rstrip() + "\n"


_BOLD_SPLIT = re.compile(r"(\*\*.+?\*\*)")


def _set_run_font(run, size_pt: float = 12, bold: bool = False) -> None:
    run.bold = bold
    run.font.size = Pt(size_pt)
    run.font.name = "Times New Roman"
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rFonts.set(qn("w:eastAsia"), "宋体")


def _add_styled_runs(paragraph, text: str, size_pt: float = 12) -> None:
    for part in _BOLD_SPLIT.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) >= 4:
            run = paragraph.add_run(part[2:-2])
            _set_run_font(run, size_pt, bold=True)
        else:
            run = paragraph.add_run(part.replace("*", ""))
            _set_run_font(run, size_pt)


def _is_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and s.count("|") >= 2


def _is_table_sep(line: str) -> bool:
    s = line.strip().replace(" ", "")
    return bool(re.match(r"^\|?(:?-+:?\|)+$", s))


def _split_table_row(line: str) -> List[str]:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return cells


def _add_markdown_table(doc: Document, rows: List[str]) -> None:
    parsed = [_split_table_row(r) for r in rows if not _is_table_sep(r)]
    parsed = [r for r in parsed if any(c for c in r)]
    if not parsed:
        return
    ncols = max(len(r) for r in parsed)
    table = doc.add_table(rows=len(parsed), cols=ncols)
    table.style = "Table Grid"
    for i, row in enumerate(parsed):
        for j in range(ncols):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            _add_styled_runs(p, row[j] if j < len(row) else "", size_pt=10.5)


def markdown_to_docx_bytes(md: str) -> bytes:
    """把报告 Markdown 转为 .docx 字节。"""
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    lines = md.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if _is_table_row(stripped):
            block = []
            while i < len(lines) and _is_table_row(lines[i].strip()):
                block.append(lines[i].strip())
                i += 1
            _add_markdown_table(doc, block)
            continue
        if stripped in ("---", "***", "___"):
            i += 1
            continue
        if stripped.startswith("> "):
            p = doc.add_paragraph()
            _add_styled_runs(p, stripped[2:], size_pt=10.5)
            i += 1
            continue
        heading_m = re.match(r"^(#{1,3})\s+(.+)$", stripped)
        if heading_m:
            level = len(heading_m.group(1))
            p = doc.add_heading("", level=level)
            size = {1: 16, 2: 14, 3: 13}[level]
            _add_styled_runs(p, heading_m.group(2), size_pt=size)
            if level == 1:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue
        list_m = re.match(r"^[-*]\s+(.+)$", stripped) or re.match(
            r"^\d+[.)]\s+(.+)$", stripped)
        if list_m:
            p = doc.add_paragraph(style="List Bullet")
            _add_styled_runs(p, list_m.group(1))
            i += 1
            continue
        p = doc.add_paragraph()
        _add_styled_runs(p, stripped)
        i += 1

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def call_llm(prompt: str, context: Dict) -> str:
    """优先调用 DeepSeek 生成报告; 无 Key 或失败则回退 mock_llm_call。"""
    resp = chat([{"role": "user", "content": prompt}], temperature=0.4)
    if resp.ok and resp.content.strip():
        logger.info("报告由 %s/%s 生成", resp.backend, resp.model)
        return resp.content
    logger.warning("LLM 不可用 (%s), 使用本地兜底报告", resp.error)
    return mock_llm_call(prompt, context)


# =====================================================================
# 页面
# =====================================================================
st.markdown(
    """
<style>
.lab-credit {
    text-align: right;
    font-size: 0.82rem;
    line-height: 1.55;
    color: #334155;
    padding-top: 0.45rem;
}
.lab-credit .org { font-weight: 600; color: #1a1a1a; }
.lab-credit a { color: #1d4ed8; text-decoration: none; }
</style>
""",
    unsafe_allow_html=True,
)

col_title, col_credit = st.columns([2.1, 1.15])
with col_title:
    st.title("臭氧氧化自动化设计平台")
    st.markdown("按流量反搜结构、查表匹配k值、核算去除率并生成报告")
with col_credit:
    st.markdown(
        """
<div class="lab-credit">
<div class="org">中国矿业大学(北京)</div>
<div>化学与环境工程学院</div>
<div>水处理实验室·王建兵教授团队研发</div>
<div>项目负责人:王春辉</div>
<div>联系邮箱:<a href="mailto:wangchunhui97@163.com">wangchunhui97@163.com</a></div>
</div>
""",
        unsafe_allow_html=True,
    )
st.divider()

# ---------------- 侧边栏: 动态级联输入 ----------------
with st.sidebar:
    st.header("水质工况输入")

    industry_options = list(UI_INDUSTRIES.keys())
    industry = st.selectbox("行业领域", industry_options,
                            key="industry_select_v10")
    available_names = names_for(industry)

    target_cod = st.number_input(
        "COD 浓度 (mg/L)", min_value=0.0, max_value=100000.0,
        value=0.0, step=10.0, key="target_cod_v2",
        help="进水 COD。未填污染物明细时, 按该行业最典型 5 种分摊。")
    st.caption("未测请填0mg/L，系统将根据特征污染物进行设计")

    pollutant_count = st.number_input(
        "特征污染物种类数 N", min_value=0, max_value=25, value=0, step=1,
        key="pollutant_count",
        help="0 表示不填明细, 由系统按典型污染物补全")

    st.divider()
    st.subheader("污染物明细")

    user_rows: List[Dict] = []
    for i in range(int(pollutant_count)):
        name = st.selectbox(
            f"污染物 {i + 1}", available_names,
            key=f"pollutant_name_{industry}_{i}")
        concentration = st.number_input(
            f"浓度 {i + 1} (mg/L)", min_value=0.0, max_value=100000.0,
            value=0.0, step=10.0, key=f"pollutant_conc_{industry}_{i}")
        user_rows.append({
            "name": name,
            "concentration": float(concentration),
        })

    st.divider()
    flow_rate = st.number_input(
        "处理水量 (t/day)", min_value=0.0, max_value=200000.0,
        value=0.0, step=50.0, key="flow_rate")
    target_removal_pct = st.number_input(
        "目标 COD 去除率 (%)", min_value=10.0, max_value=99.0,
        value=90.0, step=1.0, key="target_removal_pct",
        help="用于反推达到该去除率所需的表观 k, 再与母体表匹配。")

    st.divider()
    st.subheader("强化技术条件")
    cat_labels = [x[0] for x in CATALYST_OPTIONS]
    pack_labels = [x[0] for x in PACKING_OPTIONS]
    bub_labels = [x[0] for x in BUBBLE_OPTIONS]
    cat_zh = st.selectbox("催化剂类型", cat_labels, key="catalyst_type_v1")
    pack_zh = st.selectbox("催化剂颗粒及堆积", pack_labels, key="packing_type_v1")
    bub_zh = st.selectbox("气泡大小", bub_labels, key="bubble_type_v1")
    catalyst_bin = dict(CATALYST_OPTIONS)[cat_zh]
    packing_bin = dict(PACKING_OPTIONS)[pack_zh]
    bubble_bin = dict(BUBBLE_OPTIONS)[bub_zh]
    st.caption("默认: 负载型金属氧化物 + 固定床 2-5 mm + 微米气泡, 三项倍率均为 1。")

    st.divider()
    status = backend_status()
    if status.get("deepseek"):
        st.success("DeepSeek API 已配置")
    elif not status.get("qwen"):
        st.warning("未配置 LLM API Key, 报告将由本地公式生成")

# ---------------- 主界面: ThOD 换算 ----------------
pollutants, fill_mode, fill_note = resolve_pollutants(
    industry, float(target_cod), user_rows)
resolved_cod = sum(p["concentration"] * p["thod"] for p in pollutants)
if fill_mode == "overflow":
    total_cod = resolved_cod
elif float(target_cod) > 0:
    total_cod = float(target_cod)
else:
    total_cod = resolved_cod
flow_m3h = flow_rate / 24.0
daily_cod_load = total_cod * flow_rate / 1000.0   # kg COD/day

st.subheader("水质当量换算")
if fill_note:
    if fill_mode in ("associated", "typical_top5"):
        st.info(fill_note)
    elif fill_mode in ("overflow", "shortfall", "empty"):
        st.warning(fill_note)
col1, col2, col3, col4 = st.columns(4)
col1.metric("设计 COD", f"{total_cod:.1f} mg/L",
            help="用户填写的 COD; 明细超出时以明细为准")
col2.metric("处理水量", f"{flow_rate:.0f} t/day", f"{flow_m3h:.1f} m³/h")
col3.metric("日 COD 负荷", f"{daily_cod_load:.1f} kg/d")
col4.metric("污染物种类", f"{len(pollutants)} 种", industry)
_kinfo_view = enhance_k(*mean_base_k(pollutants), catalyst_bin, packing_bin, bubble_bin)
st.caption(
    f"当前技术倍率: {_kinfo_view['formula']}；"
    f"k1 {_kinfo_view['k1_base']:.4f} → {_kinfo_view['k1_eff']:.4f} 1/min"
)

_rec_view = None
if float(flow_rate) > 0 and total_cod > 0:
    with st.spinner("CFD-ML 反向搜索最优结构..."):
        _rec_view = cached_recommend(
            float(flow_rate), float(_kinfo_view["k1_base"]),
            float(_kinfo_view["k2_base"]), float(total_cod),
            float(_kinfo_view["k_scale"]))
if _rec_view:
    st.subheader("CFD-ML 推荐反应器")
    n_u = int(_rec_view["n_units"])
    unit_note = f"并列 {n_u} 座" if n_u > 1 else "单座"
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("塔高 / 直径", f"{_rec_view['H_m']:.2f} / {_rec_view['D_m']:.2f} m", unit_note)
    r2.metric("床层", f"{_rec_view['bed_frac']*100:.0f}%",
              f"{_rec_view['bed_h_m']:.2f} m")
    r3.metric("HRT / N", f"{_rec_view['hrt_min']:.0f} min",
              f"N={_rec_view['n_cstr']:.2f}")
    r4.metric("预估 COD 去除率", f"{_rec_view['cod_removal']*100:.1f}%",
              f"压降 {_rec_view['dp_kpa']:.0f} kPa")
    st.caption(
        f"气液比 {_rec_view['glr']:.1f}, 单座液量 {_rec_view['Ql_m3h']:.2f} m³/h, "
        f"几何容积合计 {_rec_view['total_geom_vol_m3']:.1f} m³。"
        f"在去除率不低于网格最优 97% 的方案中取容积最小者。"
    )

_inv_view = None
if float(flow_rate) > 0 and total_cod > 0:
    _ens = tuple(str(p.get("en") or "") for p in pollutants if p.get("en"))
    _iid = UI_INDUSTRIES.get(industry, "")
    with st.spinner("按目标去除率反推所需 k..."):
        _inv_view = cached_inverse_k(
            float(flow_rate), float(total_cod),
            float(target_removal_pct) / 100.0, _iid, _ens,
            float(_kinfo_view["k_scale"]))
if _inv_view:
    st.subheader("反向搜索所需 k")
    hydro = _inv_view["hydro"]
    sel = _inv_view["selected"]
    k1v, k2v, k3v, k4v = st.columns(4)
    k1v.metric("水力 HRT / N", f"{hydro['hrt_min']:.0f} min",
               f"N={hydro['n_cstr']:.2f}")
    k2v.metric("所需 k1 (基准)", f"{_inv_view['k1_required']:.4f} 1/min",
               f"k2={_inv_view['k2_required']:.4f}")
    k3v.metric("所需 k1 (强化后)", f"{_inv_view['k1_eff_required']:.4f} 1/min")
    if sel.get("k1") is not None:
        k4v.metric("所选污染物 k1", f"{sel['k1']:.4f} 1/min")
    else:
        k4v.metric("所选污染物 k1", "未命中")
    if sel.get("achieved_removal") is not None:
        st.caption(
            f"当前表中 k 在该水力条件下预估去除率 "
            f"{sel['achieved_removal']*100:.1f}% (目标 {target_removal_pct:.0f}%)。"
        )
    if not _inv_view.get("reachable"):
        st.warning("当前流量对应的水力 HRT 不足以达到目标去除率, 即使 k 取上限。")
    match_rows = []
    for m in _inv_view.get("matches") or []:
        match_rows.append({
            "行业": m["industry_zh"],
            "污染物": _pollutant_zh(m["pollutant"]),
            "k1": round(m["k1"], 5),
            "k2": round(m["k2"], 5),
            "相对误差": f"{m['rel_err']*100:.1f}%",
            "k/所需": f"{m['k_ratio']:.2f}",
        })
    if match_rows:
        st.caption("母体表中与所需 k 最接近的污染物 (同污染物、同行业优先)。")
        st.dataframe(match_rows, use_container_width=True, hide_index=True)

_cmp = metrics_table()
if not _cmp.empty:
    with st.expander("CFD-ML 模型对比 (测试集)", expanded=False):
        st.caption("150 组 80/20 划分, 5 折网格搜索。每项目标取测试 R2 最高者用于预测。")
        st.dataframe(_cmp, use_container_width=True, hide_index=True)

with st.expander("ThOD 换算明细", expanded=True):
    st.table([{
        "污染物": p["name"],
        "浓度 (mg/L)": round(p["concentration"], 2),
        "ThOD 系数": p["thod"],
        "COD 贡献 (mg/L)": round(p["concentration"] * p["thod"], 2),
        "占比": f"{(p['concentration'] * p['thod'] / total_cod * 100) if total_cod else 0:.1f}%",
        "来源": SOURCE_LABEL.get(p.get("source", ""), p.get("source", "")),
    } for p in pollutants])

st.divider()

# ---------------- 报告生成 ----------------
st.subheader("设计与经济性分析报告")
left, right = st.columns([1, 2])
with left:
    generate = st.button("生成设计与经济性分析报告", type="primary",
                         use_container_width=True)
with right:
    st.caption("点击后先执行知识库 (RAG) 检索, 再按固定模板拼装 Prompt 交由 LLM 生成报告。")

if generate:
    if float(flow_rate) <= 0:
        st.error("请填写处理水量。")
        st.stop()
    if total_cod <= 0:
        st.error("等效初始 COD 为 0, 请填写 COD 或污染物浓度。")
        st.stop()

    pollutant_details = "; ".join(
        f"{p['name']} {p['concentration']:.1f} mg/L (ThOD {p['thod']})"
        for p in pollutants)

    with st.status("知识库检索中...", expanded=False) as status_box:
        k1_base, k2_base = mean_base_k(pollutants)
        kinfo = enhance_k(k1_base, k2_base, catalyst_bin, packing_bin, bubble_bin)
        tech_rag = search_k_rag(
            catalyst_bin, packing_bin, bubble_bin, pollutants)
        industry_rag = mock_rag_search(industry, pollutants, total_cod)
        rag_context = tech_rag + "\n\n" + industry_rag
        status_box.update(label="知识库检索完成", state="complete")

    with st.expander("RAG 检索上下文", expanded=False):
        st.text(rag_context)

    expected_removal = predict_with_surrogate(
        flow_rate, total_cod, k_scale=kinfo["k_scale"],
        k1=kinfo["k1_base"], k2=kinfo["k2_base"])
    rec = cached_recommend(
        float(flow_rate), float(kinfo["k1_base"]), float(kinfo["k2_base"]),
        float(total_cod), float(kinfo["k_scale"]))
    if rec:
        expected_removal = (
            f"{rec['cod_removal']*100:.1f}% (CFD-ML 推荐结构 + 模块3 CRN, "
            f"HRT {rec['hrt_min']:.0f} min, N={rec['n_cstr']:.2f})")
    ens_t = tuple(str(p.get("en") or "") for p in pollutants if p.get("en"))
    inv = cached_inverse_k(
        float(flow_rate), float(total_cod),
        float(target_removal_pct) / 100.0,
        UI_INDUSTRIES.get(industry, ""), ens_t, float(kinfo["k_scale"]))

    prompt = LLM_PROMPT_TEMPLATE.format(
        industry=industry,
        flow_rate=f"{flow_rate:.0f}",
        total_cod=f"{total_cod:.1f}",
        pollutant_details=pollutant_details,
        rag_context=rag_context,
        catalyst_label=kinfo["catalyst_label"],
        packing_label=kinfo["packing_label"],
        bubble_label=kinfo["bubble_label"],
        k_formula=kinfo["formula"],
        k1_base=f"{kinfo['k1_base']:.4f}",
        k2_base=f"{kinfo['k2_base']:.4f}",
        k1_eff=f"{kinfo['k1_eff']:.4f}",
        k2_eff=f"{kinfo['k2_eff']:.4f}",
        crn_removal=expected_removal,
        **rec_prompt_fields(rec),
        **inverse_prompt_fields(inv, float(target_removal_pct)),
    )

    context = {
        "industry": industry,
        "flow_rate": flow_rate,
        "total_cod": total_cod,
        "pollutants": pollutants,
        "expected_removal": expected_removal,
        "catalyst_label": kinfo["catalyst_label"],
        "packing_label": kinfo["packing_label"],
        "bubble_label": kinfo["bubble_label"],
    }

    with st.status("大模型生成报告中...", expanded=False) as status_box:
        report_md = sanitize_report(call_llm(prompt, context))
        status_box.update(label="报告生成完成", state="complete")

    econ_kw = {}
    if rec:
        econ_kw = {
            "design_removal": float(rec["cod_removal"]),
            "hrt_min": float(rec["hrt_min"]),
            "volume_m3": float(rec["total_geom_vol_m3"]),
            "bed_frac": float(rec["bed_frac"]),
        }
    econ = estimate_economics(flow_rate, total_cod, **econ_kw)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("预估 COD 去除率", expected_removal.split(" ")[0])
    m2.metric("臭氧需求量", f"{econ['o3_kg_per_day']:.1f} kg/d")
    m3.metric("反应器有效容积", f"{econ['volume_m3']:.1f} m³",
              f"HRT {econ['hrt_min']:.0f} min")
    m4.metric("综合吨水成本", f"{econ['total_cost']:.2f} 元/m³")

    st.divider()
    st.markdown(report_md)
    st.download_button(
        "下载报告 (Word)", data=markdown_to_docx_bytes(report_md),
        file_name=f"ozonation_report_{industry}_{int(flow_rate)}tpd.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
else:
    st.info("请在左侧完成工况输入, 然后点击 **生成设计与经济性分析报告**。")
