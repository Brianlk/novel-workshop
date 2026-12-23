# 答辩 PPT 结构大纲：小说工坊——基于 ELM 的中文文风识别与生成

## 第 1 页：封面
- 题目、课程名称、成员（闭天皓 60%、谢雨桐 40%）、日期。

## 第 2 页：项目背景
- 「小说工坊」本地写作辅助系统的痛点：风格化生成需要识别与验证作者文风。
- 设计目标：轻量、可解释、可离线部署；外部 LLM 负责生成，本地 ELM 负责识别与验证。
- 分工与工作量比例：闭天皓 60%、谢雨桐 40%。

## 第 3 页：系统架构
- 四层结构：多作者语料 → 27 维特征与扩增 → 纯 NumPy ELM → API / Web / 边缘端。
- 关键口径：`FEATURE_ORDER` 训练、推理、Web、边缘端共享；`FEATURE_VERSION` 校验。
- 模块映射：`backend/ml/*`、`backend/api/style_classifier.py`、`backend/viz/charts.py`、`web/*`、`edge/pi_run.py`。

## 第 4 页：数据获取与 27 维特征
- 语料：`data/corpus` 四位公版作者正本小说 `曹雪芹.txt`、`施耐庵.txt`、`吴承恩.txt`、`罗贯中.txt`。
- `TextChunker` 切片（目标 800 / 最小 200 字）+ 作者标签：原始样本 2854，扩增倍数 1 后训练集 4566、测试集 571。
- 27 维分组：节奏 9、标点 9、功能词 8、对白 1；rate 类按每千有效字符计。
- 样本扩增：同义词替换、句子乱序、离线近似回译、特征扰动（仅训练集）。

## 第 5 页：ELM 训练与评估
- 原理：随机 `W`、`b` + Sigmoid，`β = pinv(H) @ Y` 伪逆解析求解，无需迭代。
- 流程：8:2 分层划分 → 27 维向量化 → `fit` → 评估 → `.npz` + `metrics.json` 保存；
  `sweep_params.py` 做 10 组参数寻优。
- 最优参数：`hidden=512`、`augment_times=1`、`train_ratio=0.8`、`seed=42`。
- 指标：训练集准确率 0.9459、测试集准确率 0.9177、宏平均 F1 0.9171、加权 F1 0.9180。
- 图表：混淆矩阵 `ml_artifacts/reports/style_elm_confusion_matrix.png`；
  特征分布 `style_elm_feature_distribution.png`；文风雷达图 `style_elm_style_radar.png`；
  寻优曲线 `ml_artifacts/sweep/sweep_hidden.png`、`sweep_augment.png`、`sweep_train_ratio.png`（matplotlib 延迟导入，已出图）。

## 第 6 页：实验结果与参数寻优
- 10 组寻优结果（测试准确率 / 宏平均 F1，见 `ml_artifacts/sweep/sweep_results.md`）：
  - 隐层 64 `0.7968 / 0.7993`、128 `0.8739 / 0.8744`、256 `0.9107 / 0.9109`、512 `0.9177 / 0.9171`
  - 扩增 0 `0.8739 / 0.8744`、1 `0.8739 / 0.8744`、2 `0.8722 / 0.8727`
  - 训练比例 0.6 `0.8546 / 0.8560`、0.7 `0.8610 / 0.8618`、0.8 `0.8739 / 0.8744`
- 三张寻优曲线：`ml_artifacts/sweep/sweep_hidden.png`、`sweep_augment.png`、`sweep_train_ratio.png`。
- 最优组合 `hidden=512` 测试准确率 **91.77%**、宏 F1 **91.71%**；隐层增大明显提升，扩增影响很小，训练比例 0.8 最佳。
- 混淆矩阵（类别顺序 吴承恩、施耐庵、曹雪芹、罗贯中）：
  `[[133,1,0,0],[0,155,7,15],[0,8,141,4],[0,7,5,95]]`，见 `ml_artifacts/reports/style_elm_confusion_matrix.png`。

## 第 7 页：Web 演示与 API
- 接口：`/api/classify/health`、`/api/classify/predict`、`/api/classify/style-pipeline`。
- 风格生成链路：ELM 识别 → 参考片段检索 → Prompt 构建 → 外部 LLM 生成 → ELM 验证 + 雷达图。
- Web 端：Provider 与模型级联下拉框，数据来自 `/api/providers`；错误码 422 / 503 / 502。
- `/api/classify/predict` 返回中文作者名（`predicted_author`）与中文概率键，如「罗贯中 49.8%」；`_load_model` 缓存：同一模型只加载一次。

## 第 8 页：边缘端协同
- `edge/pi_run.py`：仅依赖 NumPy，复用训练端 27 维特征口径与 `.npz` 模型，映射中文作者名。
- CLI：`python -m edge.pi_run --model <elm_model.npz> --text "..."`。
- 输出：预测作者（中文名）、概率分布、推理耗时（约 0.9 ms，27 维特征）；全程离线。
- 主机端 vs 边缘端：主机训练与 LLM 生成，边缘低算力本地识别与验证。

## 第 9 页：测试与验证
- 内存 SQLite 注入，不触碰真实用户数据库；Ruff 全通过、pytest 全部通过。
- 覆盖：27 维特征、ELM 训练/保存/加载一致性、扩增函数、422/503/502 边界、
  `_load_model` 单次加载、`/api/providers`、中文作者名映射与 metrics 缺失回退、图表 graceful degradation。

## 第 10 页：分工与工作量
- 闭天皓 60%：特征向量化、扩增、ELM、训练/评估、API、集成与修正。
- 谢雨桐 40%：语料整理、Web 页面、单元测试、边缘端部署文档与可视化联调。

## 第 11 页：总结与展望
- 成果：本地可解释 ELM 文风识别（最优测试准确率 91.77%）+ 外部 LLM 生成 + 边缘端离线部署的完整闭环。
- 局限：统计型浅层特征对长篇语境刻画有限；扩增对统计特征增益小。
- 展望：丰富扩增策略、优化特征分组、补充多语料对比实验与可视化结果。
