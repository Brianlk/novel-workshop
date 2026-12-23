# 项目计划书：小说工坊——基于 ELM 的中文文风识别与生成

## 一、项目背景与目标

围绕「小说工坊」本地写作辅助系统，实现一个轻量、可解释、可离线部署的文风识别与风格化生成模块：
用本地 ELM 从多作者语料中学习文风判别能力，识别输入文本的作者风格，并对外部 LLM 生成文本做文风验证；
识别能力下沉至树莓派边缘端，生成能力保留在主机端调用外部 LLM。

分工与工作量比例：**闭天皓 60%**、**谢雨桐 40%**。

## 二、课程六环节计划

### 环节一：数据获取
- 语料为 `data/corpus` 下四位公版作者正本小说：`曹雪芹.txt`、`施耐庵.txt`、`吴承恩.txt`、`罗贯中.txt`。
- 用 `TextChunker` 切片（目标 800 字、最小 200 字），得到原始样本 2854 条，生成带作者标签的样本。
- 明确语料来源（公版正本）、规模与版权说明，保证训练/测试同源。
- 负责人：谢雨桐（语料整理与切片接入）。

### 环节二：特征提取与样本扩增
- 复用 `StyleAnalyzer.analyze()` 的 27 维文风特征（节奏 9 + 标点 9 + 功能词 8 + 对白 1），
  固化 `FEATURE_ORDER`，训练/推理/Web 三方共享同一顺序，并用 `validate_feature_order()` 校验。
- 实现文本扩增：`synonym_replace`（同义词替换）、`shuffle_sentences`（句子乱序）、
  `paraphrase_roundtrip`（离线近似回译）、`perturb_features`（特征高斯扰动）。
- 扩增仅作用于训练集，防止测试集泄漏。
- 负责人：闭天皓（特征向量化与扩增实现）。

### 环节三：模型学习训练
- 纯 NumPy 实现 ELM：随机隐层 `W`、`b`（Sigmoid 激活），输出权重 `β = pinv(H) @ Y` 解析求解。
- 按标签分层做 8:2 训练/测试划分，扩增倍数 1 后训练集 4566、测试集 571，记录准确率、宏平均 F1、加权 F1、混淆矩阵。
- 用 `backend/ml/sweep_params.py` 做 10 组参数寻优（隐层 64/128/256/512、扩增 0/1/2、训练比例 0.6/0.7/0.8），
  得到最优组合 `hidden=512`、`augment_times=1`、`train_ratio=0.8`、`seed=42`：训练集准确率 0.9459、
  测试集准确率 0.9177、宏平均 F1 0.9171、加权 F1 0.9180；混淆矩阵（类别顺序 吴承恩、施耐庵、曹雪芹、罗贯中）
  为 `[[133,1,0,0],[0,155,7,15],[0,8,141,4],[0,7,5,95]]`。
  结论：隐层节点从 64 增到 512 指标明显上升；扩增倍数对 27 维统计特征影响很小；训练比例 0.8 最佳。
- 模型以 `.npz` 保存（含特征顺序与版本校验），指标写入 `metrics.json`；图表见
  `ml_artifacts/sweep/sweep_hidden.png`、`sweep_augment.png`、`sweep_train_ratio.png` 与
  `ml_artifacts/reports/style_elm_confusion_matrix.png` 等。
- 负责人：闭天皓（ELM 与训练/评估/寻优脚本）。

### 环节四：系统实现
- 新增 `/api/classify/health`、`/api/classify/predict`、`/api/classify/style-pipeline`；
  外部 LLM 只负责生成，本地 ELM 负责识别与验证；`_load_model` 只加载一次。
- `/api/classify/predict` 与 Web 端均读取 `metrics.json` 的 `classes`，返回中文作者名与中文概率键
  （如 `predicted_author="罗贯中"`），缺失时回退字符串索引。
- Provider 由 `/api/providers` 提供，Web 端用级联下拉框选择服务商与模型。
- 可视化模块延迟导入 matplotlib，图表输出到 `reports/`。
- 负责人：闭天皓（API 与训练侧），谢雨桐（Web 页面与可视化联调）。

### 环节五：测试与识别
- 单元测试覆盖 27 维特征、ELM fit/predict/save/load、扩增函数、API 的 422/503/502 边界、
  `_load_model` 单次加载、`/api/providers` 与中文名映射及缺失回退；测试注入内存 SQLite，不触碰真实用户数据库。
- 边缘端 `edge/pi_run.py` 仅依赖 NumPy，复用训练端特征口径与中文作者名映射，输出预测作者、
  概率分布与推理耗时（27 维特征约 0.9 ms），全程离线。
- 负责人：谢雨桐（测试用例与边缘端部署文档），闭天皓（接口修正与集成）。

### 环节六：总结
- 汇总实验结果、分工贡献与环境限制，撰写实践报告与答辩 PPT。
- 图表已由 matplotlib 生成并归档至 `ml_artifacts/reports/` 与 `ml_artifacts/sweep/`。
- 负责人：闭天皓 60%、谢雨桐 40% 共同完成。

## 三、进度与里程碑

| 阶段 | 交付物 | 主要承担 |
|---|---|---|
| 1 | 语料切片与 27 维特征口径确认 | 谢雨桐 / 闭天皓 |
| 2 | ELM 核心、扩增、训练与评估脚本 | 闭天皓 |
| 3 | 分类 API、Web 下拉框、可视化 | 闭天皓 / 谢雨桐 |
| 4 | 单元测试与边缘端脚本 | 谢雨桐 / 闭天皓 |
| 5 | 报告、PPT 与答辩 | 共同（60% / 40%） |

## 四、风险与约束

- 不改动既有核心文件（`features.py`、`chunker.py`、`llm/base.py`、`prompt_builder.py`、`settings.py`），
  `app_factory.py` 仅追加路由与静态挂载，保持现有路由不变。
- 本地 ELM 使用纯 NumPy，避免引入 PyTorch / ONNX / sklearn 等重型依赖；matplotlib 可选、延迟导入。
- 当前环境已安装 matplotlib，混淆矩阵、特征分布、文风雷达图与参数寻优曲线均已生成并归档。
