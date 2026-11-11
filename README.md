# 臭氧氧化自动化设计平台 V2

面向难降解废水深度处理，按流量自动反推臭氧反应器并生成报告。

当前发布版本：**V2**。相对 V1 的增改见 [用户说明-V2.md](用户说明-V2.md)。

四模块闭环：CFD-ML 按流量反推结构，文献库匹配 k 值，CRN 核算去除率，界面输出设计与运行成本报告。

## 功能

- **模块1 CFD-ML**：由处理水量反推塔高、直径、床层比等结构；未达标时明确提示，并在网格近优方案中取容积较小者。
- **模块2 知识库**：在本次设计污染物中按最接近所需 k 匹配；所需 k 用串联釜公式反算。
- **模块3 CRN**：两步反应网络预估 COD 去除率；与公示串联釜公式结果分开标注。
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
