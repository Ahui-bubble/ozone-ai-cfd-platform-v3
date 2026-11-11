# 臭氧氧化自动化设计平台 V3

面向难降解废水深度处理，按流量与目标去除率反推臭氧反应器并生成报告。

当前发布版本：**V3**。V2 仍在独立仓库：https://github.com/Ahui-bubble/ozone-ai-cfd-platform（tag `V2`），本仓库不覆盖该版本。

四模块闭环：CFD-ML 按目标去除率搜索结构，文献库匹配 k 值，CRN 核算去除率，界面输出设计与运行成本报告。

## 相对 V2 的主要变化

- 侧栏目标去除率进入尺寸搜索：在 CRN ≥ 目标的方案中取容积最小；目标改变时结构、臭氧和成本跟着变。
- 扩大并列座数与塔径/塔高搜索范围；仍达不到时写明网格最高值和容积缺口。
- CRN 用 N 级稳态逐步公式，页面公示 τ、A_out、B_out 等中间值；达标和臭氧只认 CRN。
- 臭氧发生投资按万元/(kg/h) 计，与反应器单价、收费同为可改测算假设。
- 设计 k 为污染物 COD 加权后再乘技术倍率。

## 功能

- **模块1 CFD-ML**：按处理水量与目标去除率反推塔高、直径、座数等结构。
- **模块2 知识库**：在本次设计污染物中匹配 k；所需 k 仅作对照。
- **模块3 CRN**：两步反应网络预估 COD 去除率；串联釜公式只作对照。
- **模块4 界面**：Streamlit 输入工况，锁定公式核算运行成本，生成报告并下载 Word（.docx）。

## 环境

- Python 3.10+
- Windows 可用；真实 Fluent 计算需本机安装 Ansys（可选）

```bat
pip install -r requirements.txt
```

可选环境变量：`DEEPSEEK_API_KEY`（未配置时报告走本地兜底模板）。

## 启动

在项目根目录 `Ozone_AI_CFD_Platform` 下：

```bat
set PYTHONPATH=%CD%\src
python -m streamlit run src/module4_ui/app.py --server.port 8501
```

浏览器打开 http://127.0.0.1:8501

## 目录

```
src/
  module1_cfd/        CFD-ML 与 Fluent 批处理
  module2_knowledge/  文献与动力学匹配
  module3_ml/         CRN 与 k 强化
  module4_ui/         Streamlit 界面
  common/             路径与 LLM 客户端
```

数据表（`data/`）和模型权重（`models/weights/`）不随仓库发布，需在本地自行放置后才能完整运行反搜与预测。

## 作者

王春辉，中国矿业大学（北京）环境科学与工程专业博士在读。
