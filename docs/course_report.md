# 实践报告：小说工坊——基于 ELM 的中文文风识别与生成

## 分工与工作量比例

| 成员 | 工作量 | 主要承担 |
|---|---|---|
| 闭天皓 | **60%** | 27 维特征向量化与口径校验、数据扩增、ELM 纯 NumPy 实现、训练/评估脚本、分类 API、`app_factory.py` 追加接线、系统集成与接口修正 |
| 谢雨桐 | **40%** | 多作者语料整理与切片接入、Web 级联下拉框页面与样式、单元测试编写、边缘端部署文档与可视化联调 |

## 一、课程目标 1：数据获取与特征工程

掌握面向文本的语料组织、切片与特征工程方法。本项目中：
- 以多作者中文语料为输入，每个 `.txt` 文件或一级子目录对应一位作者，用 `TextChunker`
  按目标 800 字、最小 200 字切片，形成带标签样本。
- 复用 `StyleAnalyzer.analyze()` 的 **27 维文风特征**（节奏 9、标点 9、功能词 8、对白 1），
  固化 `FEATURE_ORDER`，训练、推理、Web 三方共享同一顺序，并用 `validate_feature_order()` 校验。
- 实现同义词替换、句子乱序、离线近似回译与特征扰动等样本扩增，仅作用于训练集。

## 二、课程目标 2：模型学习与算法实现

理解并实现浅层学习模型的闭式求解。本项目采用**纯 NumPy 的极限学习机（ELM）**：
- 随机生成隐层权重 `W`、`b`，Sigmoid 激活，输出权重 `β = pinv(H) @ Y` 一次性解析求解，
  无需梯度迭代与深度学习框架。
- 按标签分层做 **8:2 训练/测试划分**，模型保存为 `.npz`（含 `feature_order` 与 `feature_version` 校验），
  指标写入 `metrics.json`。
- 评估指标为**准确率、宏平均 F1、加权 F1 与混淆矩阵**（含逐类 precision/recall/F1/support）。

## 三、课程目标 3：系统实现、测试与边缘协同

具备将算法落地为完整系统并验证的能力。本项目：
- 新增 `/api/classify/health`、`/api/classify/predict`、`/api/classify/style-pipeline`，
  `_load_model` 缓存保证同一模型只加载一次；Provider 由 `/api/providers` 提供，Web 用下拉框选择。
- **职责边界**：外部 LLM 只负责按参考文风生成正文，本地 ELM 负责作者识别与生成文风验证。
- 单元测试注入内存 SQLite，不触碰真实用户数据库，覆盖 27 维特征、ELM 训练/保存/加载、
  扩增函数、422/503/502 边界与单次加载；Ruff 检查通过。
- 边缘端 `edge/pi_run.py` 仅依赖 NumPy，复用训练端 27 维特征口径，输出预测作者、概率分布与推理耗时。

## 四、具体实现（按课程六环节）

1. **数据获取**：`load_author_corpus` + `slice_author_corpus`，产出 `LabeledSample`。
2. **特征提取 / 样本扩增**：`features_vec.vectorize` / `vectorize_many`；
   `augmentation.synonym_replace` / `shuffle_sentences` / `paraphrase_roundtrip` / `perturb_features`。
3. **模型学习训练**：`dataset.stratified_split`（8:2）+ `elm.ELM.fit` + `train_elm.train` +
   `train_elm.classification_metrics` + `evaluate_elm.evaluate`；`sweep_params.py` 做 10 组参数寻优。
   语料为 `data/corpus` 四位公版作者（曹雪芹、施耐庵、吴承恩、罗贯中）正本小说，切片
   `target_chars=800`、`min_chars=200`，原始样本 2854，扩增倍数 1 后训练集 4566、测试集 571。
   最优参数 `hidden=512`、`augment_times=1`、`train_ratio=0.8`、`seed=42`，训练集准确率 0.9459、
   测试集准确率 0.9177、宏平均 F1 0.9171、加权 F1 0.9180。
4. **系统实现**：`style_classifier.router` 追加至 `app_factory.py`；`web/index.html`、
   `web/static/app.js`、`web/static/style.css`；`viz/charts.py` 延迟导入 matplotlib；
   Web 端 `/api/classify/predict` 返回中文作者名与中文概率键。
5. **测试与识别**：`test_elm.py`、`test_augmentation.py`、`test_classifier_api.py`；
   `edge/pi_run.py` 离线识别（中文作者名映射，27 维特征推理耗时约 0.9 ms）。
6. **总结**：设计文档 `docs/elm_design.md`、计划书、本报告与答辩 PPT 大纲。

## 五、实验结果分析与结论

- **最优参数与指标**：参数寻优（10 组）确定的最优组合为 `hidden=512`、`augment_times=1`、
  `train_ratio=0.8`、`seed=42`，训练集准确率 **0.9459**、测试集准确率 **91.77%**、宏平均 F1 **91.71%**、
  加权 F1 0.9180。混淆矩阵（行=真实，列=预测，类别顺序 吴承恩、施耐庵、曹雪芹、罗贯中）：

  ```
  [[133, 1, 0, 0],
   [0, 155, 7, 15],
   [0, 8, 141, 4],
   [0, 7, 5, 95]]
  ```

- **参数寻优分析**（引自 `ml_artifacts/sweep/sweep_results.md`，曲线见
  `ml_artifacts/sweep/sweep_hidden.png`、`sweep_augment.png`、`sweep_train_ratio.png`）：
  - 隐层节点（测试准确率 / 宏 F1）：64 `0.7968 / 0.7993` → 128 `0.8739 / 0.8744` →
    256 `0.9107 / 0.9109` → 512 `0.9177 / 0.9171`。**为什么 512 更好**：隐层节点增多使
    Sigmoid 随机特征映射的维度更高，伪逆解析解能拟合更复杂的作者文风边界，从 64 到 512 指标明显上升，
    在 512 处趋于饱和且仍为最优。
  - 扩增倍数：0 `0.8739 / 0.8744`、1 `0.8739 / 0.8744`、2 `0.8722 / 0.8727`。**扩增影响很小**：
    同义词替换与句子乱序几乎不改变句长分布、标点频率、功能词密度等 27 维统计特征，因此文本层扩增
    对特征向量的增益有限，扩增 2 反倒带来轻微噪声。
  - 训练集比例：0.6 `0.8546 / 0.8560`、0.7 `0.8610 / 0.8618`、0.8 `0.8739 / 0.8744`。
    **0.8 更好**：训练样本更多时隐层特征覆盖更充分、伪逆解更稳定，在测试集上泛化最好。
- **图表归档**：主模型混淆矩阵、特征分布与文风雷达图位于
  `ml_artifacts/reports/style_elm_confusion_matrix.png`、`style_elm_feature_distribution.png`、
  `style_elm_style_radar.png`；三张参数寻优曲线位于 `ml_artifacts/sweep/`。
- **测试验证**：单元测试已全部通过（含中文作者名映射与 metrics 缺失回退测试），
  Ruff 静态检查 `All checks passed`。这验证了 27 维特征口径、ELM 解析求解与 save/load 一致性、
  扩增函数输出类型/维度、API 边界码（422/503/502）、`_load_model` 单次加载与 `/api/providers` 下拉数据来源。
- **结论**：ELM 以纯 NumPy 闭式求解实现快速、可解释的文风识别，与外部 LLM 生成能力形成
  「本地识别 + 云端生成 + 本地验证」的协同架构；Web 与边缘端均映射为中文作者名，推理耗时约 0.9 ms，
  可离线部署到树莓派，兼顾低算力与可复现性。主要局限是特征为统计型浅层特征，对题材与长篇语境的刻画有限；
  后续可在扩增策略与特征分组上继续优化。

## 六、感想

通过本项目，我们完整走通了从语料处理、特征工程、模型训练、系统接线到测试与边缘部署的全流程。
ELM 的伪逆解析求解让我们直观体会到浅层模型在数据量适中场景下的效率优势，也加深了对
「特征口径一致性」重要性的认识——训练、推理、Web 与边缘端必须共享同一 `FEATURE_ORDER`，
否则模型将失效。把识别与生成解耦、让本地 ELM 负责判别与验证、外部 LLM 只负责生成，
既保证了数据安全与离线可用性，也体现了软硬件协同的工程取舍。测试中发现并修正的
「同义词替换改变字符集合」等断言细节，进一步提醒我们测试应贴合真实语义而非想当然的假设。
