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
from module3_ml.crn_ode_solver import TIS_FORMULA, solve_n_cstr, tanks_in_series_removal
from module3_ml.k_enhancement import (
    BUBBLE_OPTIONS, CATALYST_OPTIONS, PACKING_OPTIONS, enhance_k, mean_base_k,
)
from module4_ui.water_quality import (
    POLLUTANT_ZH, SOURCE_LABEL, UI_INDUSTRIES, industry_catalog, names_for,
    resolve_pollutants,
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
CALC_VERSION = "econ-v2-20261110"

LLM_PROMPT_TEMPLATE = """你是一位资深的环境工程与物理化学专家。请根据以下用户提供的水质工况，以及检索到的知识库(RAG)信息，生成一份专业的《催化臭氧氧化反应器设计与运行成本估算报告》。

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

【锁定数字（必须原样写入，禁止改写、重算或四舍五入成另一套数）】
- 计算器版本：{calc_version}
- 日水量：{flow_tpd_txt} t/d = {flow_m3h_txt} m³/h（禁止把小时流量当作日水量）
- 设计 COD：{total_cod} mg/L；日 COD 负荷：{daily_cod_load_txt} kg/d
- 几何容积（合计）：{rec_vol} m³；设计 HRT：{rec_hrt} min（定义：几何容积/小时流量×60）；N={rec_N}
- CFD-ML+CRN 预估 COD 去除率：{crn_removal_pct}%（用于臭氧用量，不是用户目标）
- 串联釜公式预估去除率：{formula_removal_pct}%（公式 {tis_formula}，k1_eff={k1_eff} 1/min，HRT={rec_hrt} min，N={rec_N}）
- 用户目标去除率：{target_removal_pct}%
- 臭氧分子量：48（不是氧气 32）
- 臭氧用量：{o3_kg_d} kg/d = 日水量×设计COD×预估去除率×1.5/1000
- 气量按全部并列塔合计：{qg_total} m³/h
- 催化剂装填：{catalyst_ton} t（堆积密度 1.20 t/m³）
- 运行成本分项（元/m³）：电费 {elec_cost}，氧源 {lox_cost}，催化剂折旧 {catalyst_cost}，合计 {total_cost}
- 估算设备投资：{capex} 万元；按假设处理收费 15 元/m³ 的静态回收期：{payback}
- 用户已选强化：{catalyst_label} / {packing_label} / {bubble_label}，倍率已计入 k_eff。禁止再叠加未选用的催化剂或 pH，禁止把 {crn_removal_pct}% 改写成约 90%。禁止引用用户未输入的模块3优化结果。
- 知识库(RAG)仅作背景，不得覆盖用户已选条件。

【经济性分析基准单价】
1. 电费基准：0.7 元/kWh (水泵、气液混合泵、臭氧发生器及冷却)。
2. 氧源基准 (液氧)：1.0 元/kg。
3. 催化剂基准：80,000 元/吨，寿命 3 年，每年 330 天。

【报告输出要求】
请严格按照以下结构输出报告，语气需严谨专业：
1. **水质特性与降解难点**（污染物占比以本页明细为准，酚类合计若为 100% 不得写成 83.2%）。
2. **反应器与操作条件设计** (臭氧投加量必须用锁定的 {o3_kg_d} kg/d、HRT 必须用 {rec_hrt} min)。
3. **预期降解效能** (写明 CFD-ML+CRN 为 {crn_removal_pct}%，串联釜公式为 {formula_removal_pct}%，未达标则明确未达标)。
4. **运行成本与投资估算明细**：
   - 电费估算 (元/m³)
   - 氧源消耗估算 (元/m³)
   - 催化剂折旧分摊 (元/m³)
   - 综合吨水运行成本 (元/m³)
   - 设备投资与静态回收期（用锁定数字）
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
            "煤化工废水含酚类与杂环氮化物, 芳环稳定, 单纯臭氧化去除率通常低于 40%（行业背景, 不得覆盖用户已选催化剂）。",
            "文献中 Mn-Ce/Al2O3 等催化剂可提高表观 k, 仅当用户选用该催化剂时才可作为设计依据。",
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
    header = (f"[行业背景 {len(lines)} 条, 不得覆盖用户已选强化条件] 行业={industry}, "
              f"目标污染物={pollutant_names}, 等效 COD={total_cod:.1f} mg/L")
    return header + "\n" + "\n".join(f"- {line}" for line in lines)


def mock_llm_call(prompt: str, context: Dict) -> str:
    """
    离线兜底报告生成器。

    经济核算完全按 Prompt 模板中的强制基准 (0.7 元/kWh、1.0 元/kg 液氧、
    8 万元/吨催化剂 3 年寿命) 用确定性公式算出, 数字可复核。
    """
    econ = context.get("econ") or estimate_economics(
        context["flow_rate"], context["total_cod"])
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


DESIGN_REMOVAL = 0.65       # 仅当无模型预估时的回退去除率
O3_TO_COD_RATIO = 1.5       # g O3 / g 被去除 COD
O3_ENERGY = 10.0            # kWh/kg O3
O3_YIELD_FROM_LOX = 0.10    # 臭氧发生器出口臭氧质量分数
O3_MW = 48.0                # 臭氧分子量, 不是氧气 32
PUMP_ENERGY_PER_M3 = 0.15   # kWh/m³, 仅按液体流量计水泵+混合, 不用空气质量套水头
CATALYST_BULK_T_M3 = 1.20   # t/m³, ρ=1200 kg/m³
REACTOR_CAPEX_PER_M3 = 12000.0
O3_CAPEX_PER_KG_D = 12000.0
TARIFF_YUAN_PER_M3 = 15.0


def estimate_economics(flow_rate_tpd: float, total_cod: float,
                       design_removal: float = DESIGN_REMOVAL,
                       hrt_min: float = 40.0,
                       volume_m3: Optional[float] = None,
                       bed_frac: float = 0.30,
                       n_units: int = 1,
                       qg_unit_m3h: float = 0.0) -> Dict:
    """确定性运行成本与投资估算。臭氧按模型预估去除率, 日水量= t/d。"""
    flow_m3d = max(float(flow_rate_tpd), 1e-6)
    flow_m3h = flow_m3d / 24.0
    removed_cod = total_cod * design_removal
    o3_kg_per_day = removed_cod * flow_m3d * O3_TO_COD_RATIO / 1000.0

    kwh_per_m3 = o3_kg_per_day * O3_ENERGY / flow_m3d + PUMP_ENERGY_PER_M3
    elec_cost = kwh_per_m3 * ELEC_PRICE

    lox_kg_per_m3 = o3_kg_per_day / O3_YIELD_FROM_LOX / flow_m3d
    lox_cost = lox_kg_per_m3 * LOX_PRICE

    if volume_m3 is None:
        volume_m3 = flow_m3d / 1440.0 * hrt_min
    bed = min(max(float(bed_frac), 0.0), 0.8)
    catalyst_ton = float(volume_m3) * bed * CATALYST_BULK_T_M3
    annual_depreciation = catalyst_ton * CATALYST_PRICE / CATALYST_LIFE_YEARS
    catalyst_cost = annual_depreciation / (OPERATING_DAYS_PER_YEAR * flow_m3d)
    opex = elec_cost + lox_cost + catalyst_cost

    qg_total = max(int(n_units), 1) * max(float(qg_unit_m3h), 0.0)
    capex = (float(volume_m3) * REACTOR_CAPEX_PER_M3
             + o3_kg_per_day * O3_CAPEX_PER_KG_D)
    annual_opex = opex * OPERATING_DAYS_PER_YEAR * flow_m3d
    annual_rev = TARIFF_YUAN_PER_M3 * OPERATING_DAYS_PER_YEAR * flow_m3d
    net = annual_rev - annual_opex
    payback = (capex / net) if net > 1e-6 else None

    return {
        "design_removal": design_removal,
        "removed_cod": removed_cod,
        "o3_kg_per_day": o3_kg_per_day,
        "o3_to_cod": O3_TO_COD_RATIO,
        "o3_mw": O3_MW,
        "kwh_per_m3": kwh_per_m3,
        "elec_cost": elec_cost,
        "lox_kg_per_m3": lox_kg_per_m3,
        "lox_cost": lox_cost,
        "hrt_min": hrt_min,
        "volume_m3": volume_m3,
        "flow_m3d": flow_m3d,
        "flow_m3h": flow_m3h,
        "catalyst_ton": catalyst_ton,
        "catalyst_density": CATALYST_BULK_T_M3,
        "catalyst_cost": catalyst_cost,
        "total_cost": opex,
        "n_units": int(n_units),
        "qg_total_m3h": qg_total,
        "capex_yuan": capex,
        "capex_wan": capex / 10000.0,
        "payback_years": payback,
        "tariff": TARIFF_YUAN_PER_M3,
        "calc_version": CALC_VERSION,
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
                     k_scale: float, hrt_min: float, n_cstr: float) -> Optional[Dict]:
    try:
        hydro = {
            "hrt_min": float(hrt_min),
            "n_cstr": float(n_cstr),
            "flow_tpd": float(flow_tpd),
        }
        return inverse_search_k(
            flow_tpd=flow_tpd, initial_cod=cod,
            target_removal=target_removal, industry_id=industry_id,
            pollutants=[{"en": e} for e in ens], k_scale=k_scale,
            hydro=hydro, catalog_ens=ens)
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
    resp = chat([{"role": "user", "content": prompt}], temperature=0.1)
    if resp.ok and resp.content.strip():
        logger.info("报告由 %s/%s 生成", resp.backend, resp.model)
        return resp.content
    logger.warning("LLM 不可用 (%s), 使用本地兜底报告", resp.error)
    return mock_llm_call(prompt, context)


# =====================================================================
# 页面
# =====================================================================
def build_locked_appendix(econ: Dict, rec: Optional[Dict], kinfo: Dict,
                          target_pct: float, formula_pct: float,
                          crn_pct: float) -> str:
    pb = econ.get("payback_years")
    pb_txt = f"{pb:.1f} 年" if pb else "按假设收费无法回收"
    return f"""
## 附录 锁定核算（计算器 {econ.get('calc_version', CALC_VERSION)}）

日水量 {econ['flow_m3d']:.0f} t/d = {econ['flow_m3h']:.2f} m³/h。臭氧分子量 {O3_MW:.0f}。
臭氧用量按 CFD-ML+CRN 预估去除率 {crn_pct:.1f}% 与 1.5 g O3/g COD：{econ['o3_kg_per_day']:.1f} kg/d。
串联釜公式 {TIS_FORMULA} 预估去除率 {formula_pct:.1f}%（k 单位 1/min，HRT 单位 min）。
用户目标 {target_pct:.0f}%。已计入强化：{kinfo.get('catalyst_label','')} / {kinfo.get('packing_label','')} / {kinfo.get('bubble_label','')}，不得再叠加未选用条件。

| 成本项 | 计算依据 | 吨水成本 (元/m³) |
| --- | --- | --- |
| 电费 | {econ['kwh_per_m3']:.3f} kWh/m³ × 0.7 元/kWh | {econ['elec_cost']:.3f} |
| 氧源 (液氧) | {econ['lox_kg_per_m3']:.3f} kg/m³ × 1.0 元/kg | {econ['lox_cost']:.3f} |
| 催化剂折旧 | {econ['catalyst_ton']:.2f} t，ρ=1.20 t/m³，3 年/330 天 | {econ['catalyst_cost']:.3f} |
| **运行成本合计** | | **{econ['total_cost']:.3f}** |
| 估算设备投资 | 反应器 {REACTOR_CAPEX_PER_M3/10000:.1f} 万元/m³ + 臭氧发生 {O3_CAPEX_PER_KG_D/10000:.1f} 万元/(kg/d) | {econ['capex_wan']:.1f} 万元 |
| 静态回收期 | 假设处理收费 {TARIFF_YUAN_PER_M3:.0f} 元/m³ | {pb_txt} |
"""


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
[data-testid="stElementToolbar"] { display: none; }
.block-container { padding-bottom: 3.5rem; }
</style>
""",
    unsafe_allow_html=True,
)

col_title, col_credit = st.columns([2.1, 1.15])
with col_title:
    st.title("臭氧氧化自动化设计平台")
    st.markdown("按流量反推结构、查表匹配k值、核算去除率并生成报告")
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
        value=500.0, step=10.0, key="target_cod_v3")
    st.caption("进水 COD。未填明细时按该行业最典型 5 种分摊；填 0 表示未测，仍按典型 5 种设计。示例默认 500 mg/L。")

    pollutant_count = st.number_input(
        "特征污染物种类数 N", min_value=0, max_value=25, value=0, step=1,
        key="pollutant_count")
    st.caption("0 表示不填明细，由系统按典型污染物补全。")

    st.divider()
    st.subheader("污染物明细")

    user_rows: List[Dict] = []
    name_options = ["（未选）"] + list(available_names)
    detail_empty = False
    for i in range(int(pollutant_count)):
        name = st.selectbox(
            f"污染物 {i + 1}", name_options, index=0,
            key=f"pollutant_name_{industry}_{i}_v2")
        concentration = st.number_input(
            f"浓度 {i + 1} (mg/L)", min_value=0.0, max_value=100000.0,
            value=0.0, step=10.0, key=f"pollutant_conc_{industry}_{i}_v2")
        conc_v = float(concentration or 0.0)
        if name == "（未选）" or conc_v <= 0:
            detail_empty = True
        user_rows.append({
            "name": name if name != "（未选）" else "",
            "concentration": conc_v,
        })
    if int(pollutant_count) > 0 and detail_empty:
        st.warning("已展开明细但未填浓度，将回退到该行业典型 5 种污染物分摊。")

    st.divider()
    flow_rate = st.number_input(
        "处理水量 (t/day)", min_value=0.0, max_value=200000.0,
        value=2000.0, step=50.0, key="flow_rate_v2")
    if float(flow_rate) <= 0:
        st.error("处理水量不能为 0。")
    target_removal_pct = st.number_input(
        "目标 COD 去除率 (%)", min_value=10.0, max_value=99.0,
        value=90.0, step=1.0, key="target_removal_pct")
    st.caption("用于按串联釜公式反推达到该去除率所需的表观 k（1/min），再与母体表匹配。")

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
col1.metric("设计 COD", f"{total_cod:.1f} mg/L")
col2.metric("处理水量", f"{flow_rate:.0f} t/d")
col3.metric("日 COD 负荷", f"{daily_cod_load:.1f} kg/d")
col4.metric("污染物种类", f"{len(pollutants)} 种")
st.caption(
    f"小时流量 = 日水量/24 = {flow_m3h:.2f} m³/h。"
    f"设计 COD：填写值优先；明细折算超过填写值时以明细为准；"
    f"COD=0（未测）时按该行业最典型 5 种污染物设计。"
    f"当前行业：{industry}。"
)
_kinfo_view = enhance_k(*mean_base_k(pollutants), catalyst_bin, packing_bin, bubble_bin)

inputs_ok = float(flow_rate) > 0 and total_cod > 0
_ens = tuple(str(p.get("en") or "") for p in pollutants if p.get("en"))
_iid = UI_INDUSTRIES.get(industry, "")
_rec_view = None
_inv_view = None
_econ_view = None

if inputs_ok:
    with st.spinner("CFD-ML 反向搜索最优结构..."):
        _rec_view = cached_recommend(
            float(flow_rate), float(_kinfo_view["k1_base"]),
            float(_kinfo_view["k2_base"]), float(total_cod),
            float(_kinfo_view["k_scale"]))
if _rec_view:
    crn_pct = float(_rec_view["cod_removal"]) * 100.0
    formula_pct = float(_rec_view.get("formula_removal") or 0.0) * 100.0
    target_frac = float(target_removal_pct) / 100.0
    best_grid = float(_rec_view.get("best_removal_in_grid") or _rec_view["cod_removal"])
    missed = crn_pct + 1e-6 < float(target_removal_pct)
    if missed:
        st.error(
            f"未达目标去除率：用户目标 {target_removal_pct:.0f}%，"
            f"CFD-ML+化学反应网络(CRN)预估 {crn_pct:.1f}%。"
            f"当前不是达标设计，仅为网格内可行解。"
        )
    st.subheader("CFD-ML 推荐反应器")
    n_u = int(_rec_view["n_units"])
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("塔高 / 直径", f"{_rec_view['H_m']:.2f} / {_rec_view['D_m']:.2f} m")
    r2.metric("床层", f"{_rec_view['bed_frac']*100:.0f}%")
    r3.metric("设计 HRT", f"{_rec_view['hrt_min']:.1f} min")
    r4.metric("CRN 预估去除率", f"{crn_pct:.1f}%")
    st.caption(
        f"{'并列 '+str(n_u)+' 座' if n_u > 1 else '单座'}；"
        f"床层高 {_rec_view['bed_h_m']:.2f} m；N={_rec_view['n_cstr']:.2f}；"
        f"压降 {_rec_view['dp_kpa']:.0f} kPa。"
        f"设计 HRT = 几何容积 {_rec_view['total_geom_vol_m3']:.1f} m³ "
        f"/ 小时流量 {_rec_view['ql_total_m3h']:.2f} m³/h × 60。"
        f"CFD-ML 预测 HRT={_rec_view.get('hrt_ml_min', _rec_view['hrt_min']):.1f} min（仅对照，不参与核算）。"
    )
    st.caption(
        f"化学反应网络(CRN)预估 {crn_pct:.1f}%（两步 A→B→C，用于结构优选与臭氧用量）。"
        f"串联釜公式 {TIS_FORMULA} 预估 {formula_pct:.1f}%"
        f"（k1_eff={_kinfo_view['k1_eff']:.4f} 1/min，HRT={_rec_view['hrt_min']:.1f} min，"
        f"N={_rec_view['n_cstr']:.2f}）。两套数字不要混用。"
    )
    if missed:
        st.caption(
            f"网格内最高 CRN 去除率 {best_grid*100:.1f}%，未达目标 {target_removal_pct:.0f}%。"
            f"下列方案为「不低于网格最高值的 97%」中容积最小者，不是达标方案。"
        )
    else:
        st.caption(
            f"在 CRN 去除率不低于网格最优 {best_grid*100:.1f}% 的 97% 的方案中取容积最小。"
        )
    st.caption(
        f"气液比 {_rec_view['glr']:.1f}，单座液量 {_rec_view['Ql_m3h']:.2f} m³/h，"
        f"合计气量 {n_u * _rec_view['Qg_m3h']:.1f} m³/h。"
    )
    _econ_view = estimate_economics(
        float(flow_rate), float(total_cod),
        design_removal=float(_rec_view["cod_removal"]),
        hrt_min=float(_rec_view["hrt_min"]),
        volume_m3=float(_rec_view["total_geom_vol_m3"]),
        bed_frac=float(_rec_view["bed_frac"]),
        n_units=n_u,
        qg_unit_m3h=float(_rec_view["Qg_m3h"]),
    )

if inputs_ok and _rec_view:
    with st.spinner("按目标去除率反推所需 k..."):
        _inv_view = cached_inverse_k(
            float(flow_rate), float(total_cod),
            float(target_removal_pct) / 100.0, _iid, _ens,
            float(_kinfo_view["k_scale"]),
            float(_rec_view["hrt_min"]), float(_rec_view["n_cstr"]))
if _inv_view:
    st.subheader("反向搜索所需 k")
    hydro = _inv_view["hydro"]
    sel = _inv_view["selected"]
    sel_k1 = sel.get("k1")
    k1v, k2v, k3v, k4v = st.columns(4)
    k1v.metric("设计 HRT / N", f"{hydro['hrt_min']:.1f} min")
    k2v.metric("所需 k1 (1/min)", f"{_inv_view['k1_required']:.4f}")
    k3v.metric("所需 k1_eff (1/min)", f"{_inv_view['k1_eff_required']:.4f}")
    if sel_k1 is not None:
        k4v.metric("所选污染物 k1 (1/min)", f"{sel_k1:.4f}")
    else:
        k4v.metric("所选污染物 k1 (1/min)", "未命中")
    st.caption(
        f"公式 {_inv_view.get('formula', TIS_FORMULA)}。"
        f"HRT={hydro['hrt_min']:.2f} min，N={hydro['n_cstr']:.2f}，"
        f"目标 {target_removal_pct:.0f}% → 所需 k1={_inv_view['k1_required']:.4f} 1/min"
        f"（k2=0.375×k1={_inv_view['k2_required']:.4f} 1/min）。"
        f"与推荐反应器使用同一 HRT。"
    )
    if sel.get("pollutant"):
        st.caption(
            f"页眉/选中行：{_pollutant_zh(sel['pollutant'])} k1={sel_k1:.4f} 1/min。"
            f"匹配规则：本次设计污染物 → 同行业 → |k−所需 k| 最小。"
        )
        st.caption(
            f"技术倍率 {_kinfo_view['formula']}；"
            f"所选 k1 {sel_k1:.4f} → k1_eff {sel_k1 * _kinfo_view['k_scale']:.4f} 1/min。"
        )
    if sel.get("achieved_removal") is not None:
        st.caption(
            f"所选 k 代入串联釜公式预估去除率 "
            f"{sel['achieved_removal']*100:.1f}%（目标 {target_removal_pct:.0f}%）。"
        )
    if not _inv_view.get("reachable"):
        st.warning("当前设计 HRT 不足以达到目标去除率。")
    match_rows = []
    for m in _inv_view.get("matches") or []:
        mark = "是" if sel.get("pollutant") == m["pollutant"] else ""
        match_rows.append({
            "选中": mark,
            "行业": m["industry_zh"],
            "污染物": _pollutant_zh(m["pollutant"]),
            "k1_1每min": round(m["k1"], 5),
            "k2_1每min": round(m["k2"], 5),
            "相对误差": f"{m['rel_err']*100:.1f}%",
            "k/所需": f"{m['k_ratio']:.2f}",
        })
    if match_rows:
        st.caption("仅列出本次设计污染物（同行业）。第一行即选中项。")
        st.dataframe(match_rows, width="stretch", hide_index=True)

_cmp = metrics_table()
if not _cmp.empty:
    with st.expander("CFD-ML 模型对比（测试集）", expanded=False):
        st.caption("150 组 80/20 划分，5 折网格搜索。每项目标取测试集决定系数(R²)最高者用于预测。")
        st.dataframe(_cmp, width="stretch", hide_index=True)

with st.expander("理论需氧量(ThOD)换算明细", expanded=True):
    st.table([{
        "污染物": p["name"],
        "浓度 (mg/L)": round(p["concentration"], 2),
        "ThOD 系数": p["thod"],
        "COD 贡献 (mg/L)": round(p["concentration"] * p["thod"], 2),
        "占比": f"{(p['concentration'] * p['thod'] / total_cod * 100) if total_cod else 0:.1f}%",
        "来源": SOURCE_LABEL.get(p.get("source", ""), p.get("source", "")),
    } for p in pollutants])

if _econ_view:
    st.subheader("运行成本（锁定计算器）")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("CRN 预估去除率", f"{_econ_view['design_removal']*100:.1f}%")
    e2.metric("臭氧需求量", f"{_econ_view['o3_kg_per_day']:.1f} kg/d")
    e3.metric("几何容积", f"{_econ_view['volume_m3']:.1f} m³")
    e4.metric("吨水运行成本", f"{_econ_view['total_cost']:.2f} 元/m³")
    st.caption(
        f"臭氧 = 日水量×设计COD×CRN预估去除率×1.5/1000 = "
        f"{_econ_view['flow_m3d']:.0f}×{total_cod:.1f}×{_econ_view['design_removal']:.3f}×1.5/1000 "
        f"= {_econ_view['o3_kg_per_day']:.1f} kg/d。"
        f"分项：电费 {_econ_view['elec_cost']:.3f} + 氧源 {_econ_view['lox_cost']:.3f} "
        f"+ 催化剂 {_econ_view['catalyst_cost']:.3f} = {_econ_view['total_cost']:.3f} 元/m³。"
        f"HRT {_econ_view['hrt_min']:.1f} min。版本 {CALC_VERSION}。"
    )

st.divider()
st.subheader("设计与运行成本估算报告")
left, right = st.columns([1, 2])
with left:
    generate = st.button(
        "生成设计与运行成本估算报告", type="primary",
        width="stretch", disabled=not inputs_ok)
with right:
    st.caption("检索知识库(RAG)后，用锁定数字生成报告；大模型只写叙述，不得改数字。")

if not inputs_ok:
    st.info("请填写大于 0 的处理水量和 COD（或污染物浓度）后生成报告。")

if generate and inputs_ok and _rec_view and _econ_view:
    pollutant_details = "; ".join(
        f"{p['name']} {p['concentration']:.1f} mg/L (ThOD {p['thod']})"
        for p in pollutants)
    kinfo = _kinfo_view
    rec = _rec_view
    inv = _inv_view
    econ = _econ_view
    crn_pct = float(rec["cod_removal"]) * 100.0
    formula_pct = float(rec.get("formula_removal") or 0.0) * 100.0
    expected_removal = (
        f"{crn_pct:.1f}% (CFD-ML+CRN，HRT {rec['hrt_min']:.1f} min，"
        f"N={rec['n_cstr']:.2f})"
    )
    with st.status("知识库检索中...", expanded=False) as status_box:
        tech_rag = search_k_rag(
            catalyst_bin, packing_bin, bubble_bin, pollutants)
        industry_rag = mock_rag_search(industry, pollutants, total_cod)
        rag_context = tech_rag + "\n\n" + industry_rag
        status_box.update(label="知识库检索完成", state="complete")
    with st.expander("知识库(RAG)检索上下文", expanded=False):
        st.text(rag_context)

    pb = econ.get("payback_years")
    pb_txt = f"{pb:.1f} 年" if pb else "按假设收费无法回收"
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
        calc_version=CALC_VERSION,
        flow_tpd_txt=f"{econ['flow_m3d']:.0f}",
        flow_m3h_txt=f"{econ['flow_m3h']:.2f}",
        daily_cod_load_txt=f"{daily_cod_load:.1f}",
        crn_removal_pct=f"{crn_pct:.1f}",
        formula_removal_pct=f"{formula_pct:.1f}",
        tis_formula=TIS_FORMULA,
        o3_kg_d=f"{econ['o3_kg_per_day']:.1f}",
        qg_total=f"{econ['qg_total_m3h']:.1f}",
        catalyst_ton=f"{econ['catalyst_ton']:.2f}",
        elec_cost=f"{econ['elec_cost']:.3f}",
        lox_cost=f"{econ['lox_cost']:.3f}",
        catalyst_cost=f"{econ['catalyst_cost']:.3f}",
        total_cost=f"{econ['total_cost']:.3f}",
        capex=f"{econ['capex_wan']:.1f}",
        payback=pb_txt,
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
        "econ": econ,
    }
    with st.status("生成报告中...", expanded=False) as status_box:
        llm_md = sanitize_report(call_llm(prompt, context))
        appendix = build_locked_appendix(
            econ, rec, kinfo, float(target_removal_pct), formula_pct, crn_pct)
        report_md = llm_md.rstrip() + "\n" + appendix
        status_box.update(label="报告生成完成", state="complete")
    st.session_state["saved_report"] = {
        "md": report_md,
        "docx": markdown_to_docx_bytes(report_md),
        "name": f"ozonation_report_{industry}_{int(flow_rate)}tpd.docx",
        "econ": econ,
    }

saved = st.session_state.get("saved_report")
if saved:
    st.caption("上次生成的报告会保留，直到再次点击生成。数字以附录锁定核算为准。")
    st.markdown(saved["md"])
    st.download_button(
        "下载报告 (Word)", data=saved["docx"],
        file_name=saved["name"],
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")

st.markdown(
    '<div style="text-align:center;color:#64748b;font-size:0.85rem;padding:1.2rem 0 0.4rem;">'
    '<a href="https://beian.miit.gov.cn/" target="_blank" rel="noopener" '
    'style="color:#64748b;">京ICP备2026040395号-1</a></div>',
    unsafe_allow_html=True,
)
