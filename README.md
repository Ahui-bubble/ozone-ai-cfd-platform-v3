# 臭氧氧化自动化设计平台

面向难降解废水深度处理，按流量自动反搜臭氧反应器并生成报告。

四模块闭环：CFD-ML 按流量反搜结构，文献库匹配 k 值，CRN 核算去除率，界面输出设计与经济性报告。

## 功能

- **模块1 CFD-ML**：由处理水量反搜塔高、直径、床层比等结构；在去除率不低于网格最优 97% 的方案中取容积最小。
- **模块2 知识库**：10 行业污染物母体动力学表匹配 k 值；支持按目标去除率反向搜 k。
- **模块3 CRN**：串联釜模型核算 COD / 污染物去除率；k 可按催化剂、堆积、气泡倍率强化。
- **模块4 界面**：Streamlit 输入工况，生成设计与经济性分析报告，下载为 Word（.docx）。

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
