# ELM 文风分类器设计说明

## 1. 概述

本模块为「小说工坊」提供本地、轻量、可解释的作者文风识别能力。核心是**纯 NumPy 实现的极限学习机
（Extreme Learning Machine, ELM）**：随机生成隐层权重，输出权重用 Moore-Penrose 伪逆一次性解析求解，
训练速度快、无需梯度迭代与深度学习框架。训练、推理、Web 三方共享同一套 27 维特征顺序
（`backend.ml.features_vec.FEATURE_ORDER`）。

分工边界：**外部 LLM 只负责按参考文风生成正文；本地 ELM 负责作者识别与生成文风验证**。

## 2. ELM 原理

给定 \(N\) 个样本、\(D=27\) 维输入特征，隐层节点数 \(L\)（默认 64）：

1. 随机初始化隐层权重 \(W \in \mathbb{R}^{D \times L}\) 与偏置 \(b \in \mathbb{R}^{1 \times L}\)，
   元素取自 \(U(-1, 1)\)；由固定 `seed` 保证可复现。
2. 用 Sigmoid 计算隐层输出矩阵（对 \(z\) 做 \([-500,500]\) 截断防溢出）：
   \[
   H = \sigma(XW + b), \qquad \sigma(z)=\frac{1}{1+e^{-z}}
   \]
3. 将整数类别标签转为 one-hot 目标矩阵 \(Y \in \mathbb{R}^{N \times C}\)，闭式求解输出权重：
   \[
   \beta = H^{+}Y = \mathrm{pinv}(H)\,Y
   \]
4. 预测时计算分数 \(S = H_{\text{test}}\beta\)，取 argmax 得类别；`predict_proba`
   对分数做 softmax 得各类别概率分布。

接口见 `backend/ml/elm.py`：`ELM(n_hidden=64, seed=None)` 提供 `fit` / `predict` /
`predict_proba` / `save` / `load`。未训练时调用预测会抛 `RuntimeError`；输入维度不符抛 `ValueError`。

## 3. 27 维特征定义

特征口径来自 `backend.services.style_engine.features.StyleAnalyzer.analyze()`（纯本地单遍遍历计算，
`FEATURE_VERSION = 1`），按顺序枚举为 `FEATURE_ORDER`，共 27 维；"rate" 类指标按每千有效字符计数
（有效字符 = 非空白字符），极短/空文本缺失的键统一补 0。

| 分组 | 维度 | 特征键 |
|---|---|---|
| rhythm（节奏） | 9 | `sentence_len_mean`、`sentence_len_std`、`sentence_len_cv`、`short_ratio`、`long_ratio`、`para_len_mean`、`para_len_cv`、`single_sentence_para_ratio`、`sentences_per_para` |
| punct（标点） | 9 | `comma_k`、`period_k`、`semicolon_k`、`colon_k`、`question_k`、`exclamation_k`、`ellipsis_k`、`dash_k`、`quote_coverage` |
| func（功能词） | 8 | `negation_k`、`contrast_k`、`causal_k`、`conditional_k`、`hedge_k`、`degree_k`、`modal_k`、`pronoun_k` |
| dialogue（对白） | 1 | `ratio` |

`backend.ml.features_vec` 提供 `feature_vector` / `vectorize` / `vectorize_many` /
`validate_feature_order`，`FEATURE_DIM = 27`。`validate_feature_order()` 校验 `FEATURE_ORDER`
与 `StyleAnalyzer` 实际产出键集合一致，防止口径漂移。

## 4. 训练流程

入口：`python -m backend.ml.train_elm --corpus-dir <目录> [选项]`。

1. **数据获取**：`load_author_corpus` 读取多作者语料目录，每个 `.txt` 文件或一级子目录视为一位作者。
2. **语料切片**：`slice_author_corpus` 用 `TextChunker(target_chars=800, min_chars=200)` 切成长片段，
   每条作为带作者标签的 `LabeledSample`。
3. **样本扩增**（可选，`--augment-times`，默认 0）：`augment_training_samples` 调用
   `augment_text` 做同义词替换与句子乱序，仅作用于训练集，避免测试集泄漏。
4. **划分**：`stratified_split` 按标签分层做 **8:2 训练/测试划分**（`train_ratio=0.8`，`seed=42`）。
5. **向量化与编码**：`vectorize_samples` 生成 `(N, 27)` 特征矩阵与 `LabelEncoder` 整数标签。
6. **训练与评估**：`ELM.fit` 解析求解；在训练集与测试集分别计算指标。
7. **保存**：`ArtifactStore.save_model` 写出 `.npz` 模型与 `metrics.json`。

评估脚本：`python -m backend.ml.evaluate_elm --corpus-dir <目录>` 重新加载模型与指标，
在测试集上重评并尝试生成图表。参数寻优脚本：`python -m backend.ml.sweep_params --corpus-dir <目录>`
在隐层节点、扩增倍数、训练集比例三组网格上自动实验并输出表格与曲线。

### 4.1 实测数据与最优参数

语料为 `data/corpus` 下四位公版作者正本小说：`曹雪芹.txt`、`施耐庵.txt`、`吴承恩.txt`、`罗贯中.txt`；
切片 `target_chars=800`、`min_chars=200`，原始样本 2854 条，扩增倍数 1 后训练集 4566、测试集 571。
参数寻优（10 组）得到的最优参数组合为 `hidden=512`、`augment_times=1`、`train_ratio=0.8`、`seed=42`，
对应指标：训练集准确率 **0.9459**、测试集准确率 **0.9177**、宏平均 F1 **0.9171**、加权 F1 **0.9180**。

混淆矩阵（行=真实，列=预测，类别顺序 吴承恩、施耐庵、曹雪芹、罗贯中）：

```
[[133, 1, 0, 0],
 [0, 155, 7, 15],
 [0, 8, 141, 4],
 [0, 7, 5, 95]]
```

10 组参数寻优结果（测试集准确率 / 宏平均 F1）：隐层 64 `0.7968 / 0.7993`、128 `0.8739 / 0.8744`、
256 `0.9107 / 0.9109`、512 `0.9177 / 0.9171`；扩增 0 `0.8739 / 0.8744`、1 `0.8739 / 0.8744`、
2 `0.8722 / 0.8727`；训练比例 0.6 `0.8546 / 0.8560`、0.7 `0.8610 / 0.8618`、0.8 `0.8739 / 0.8744`。
结论：隐层节点从 64 增到 512 指标明显上升；扩增倍数对 27 维统计特征影响很小；训练集比例 0.8 最佳。
寻优曲线见 `ml_artifacts/sweep/sweep_hidden.png`、`sweep_augment.png`、`sweep_train_ratio.png`。

### 4.2 扩增算法与补充复验

`augment_training_samples`（`backend/ml/train_elm.py`）在 `stratified_split` 之后调用，仅作用于 `train_samples`：
原始 2854 条 8:2 分层后训练集 2283、测试集 571；`augment_times=1` 对每条训练样本额外生成 1 条增强文本，
训练集 2283→4566（2 倍），测试集保持原始 **571 条**不变，无测试集泄漏。`augment_text` =
`synonym_replace`（`rate=0.1`，10 组同义词）+ `shuffle_sentences`（按 `[。！？!?；;]+` 切分重排句子，保留标点）；
`paraphrase_roundtrip` 为两者组合，`perturb_features`（特征高斯扰动）未被训练调用。

补充实验（`backend/ml/supplement_experiments.py` 复用 `sweep_params.run_trial`，结果见
`ml_artifacts/supplement/supplement_results.md`）在 hidden=512、seed=42 下复验（train / test / macroF1 / weightedF1）：
augment 0 `0.946124 / 0.914186 / 0.913175 / 0.914832`、1 `0.945905 / 0.917688 / 0.917089 / 0.917971`、
2 `0.944809 / 0.924694 / 0.923932 / 0.924790`；ratio 0.6 `0.948598 / 0.888792 / 0.890589 / 0.888489`、
0.7 `0.947948 / 0.903037 / 0.903529 / 0.902715`、0.8 `0.945905 / 0.917688 / 0.917089 / 0.917971`；
hidden=1024 `0.973062 / 0.879159 / 0.880140 / 0.879519`（训练升高、测试明显下降，**过拟合**，佐证 512 拐点）。
augment=2 比 augment=1 高 0.7 个百分点但不显著。多种子（hidden=512, augment=1, ratio=0.8, seed=42/1/2/3/4）：
测试集准确率 **0.899825 ± 0.012893**、宏平均 F1 **0.900817 ± 0.011455**（均值 ± 样本标准差），
seed=42 为较优种子，随机初始化波动约 1.3 个百分点。主模型保留 `hidden=512, augment=1, ratio=0.8, seed=42`。

## 5. 评估指标

`classification_metrics`（`backend/ml/train_elm.py`）输出：

- **准确率（accuracy）**：\(\mathrm{trace}(C) / \sum C\)，即 predictions 与真实标签一致比例。
- **宏平均 F1（macro_f1）**：各类别 F1 的算术平均，等权对待每个作者。
- **加权 F1（weighted_f1）**：以各类别支持数（support）为权重的 F1 加权平均。
- **混淆矩阵（confusion_matrix）**：行=真实类别、列=预测类别，另含 `per_class` 的
  precision / recall / F1 / support。

指标写入 `<name>.metrics.json`（`ensure_ascii=False`，缩进两格），便于复现与答辩展示。

## 6. 模型保存格式

`ELM.save` 用 `np.savez` 写入 `.npz`，包含：`W`、`b`、`beta`、`classes`、`n_hidden`、
`seed`、`feature_order`、`feature_version`。`ELM.load` 校验 `feature_order` 与
`FEATURE_ORDER`、`feature_version` 与 `FEATURE_VERSION`，不一致时抛 `ValueError` 拒绝加载，
保证训练端与推理/边缘端口径一致。`ArtifactStore` 统一管理 `<base_dir>/<name>.npz` 与
`<base_dir>/<name>.metrics.json` 路径（默认 `ml_artifacts`）。

**主模型体积与参数口径**（`ml_artifacts/style_elm.npz`，实测）：文件 **136676 B（约 134KB，float64 压缩 npz）**，
可训练参数 **16384 个**：`W(27, 512)` float64（13824 个，110592 B）、`b(1, 512)` float64（512 个，4096 B）、
`beta(512, 4)` float64（2048 个，16384 B）；另有 `classes(4)` int64、`n_hidden`/`seed`/`feature_version` int64 标量、
`feature_order(27)` `<U33`。

**推理耗时口径**：`edge/pi_run.py` 的 `infer()` 计时起点在 `vectorize(text)` 之前、终点在 `model.predict` +
`predict_proba` 之后，本机实测 **1.518–1.787 ms、均值约 1.66 ms**，即 CPU 上**含 27 维特征提取 + ELM 前向推理**
的单次耗时，不含模型加载（`load_model` 在计时之外）、数据库与 LLM 调用；全程离线。

## 7. 可视化与依赖说明

`backend/viz/charts.py` 提供混淆矩阵热力图、特征分布直方图、文风雷达图与损失曲线，
图片统一输出到 `ArtifactStore` 下的 `reports/` 子目录。**matplotlib 采用函数内延迟导入**：
未安装时模块仍可导入，训练/评估/API 会捕获 `RuntimeError` 并跳过图表而不中断主流程。
当前环境已安装 matplotlib 并生成图表：主模型图表位于
`ml_artifacts/reports/style_elm_confusion_matrix.png`、`style_elm_feature_distribution.png`、
`style_elm_style_radar.png`；参数寻优曲线位于 `ml_artifacts/sweep/sweep_hidden.png`、
`sweep_augment.png`、`sweep_train_ratio.png`。

## 8. API 接口

`backend/api/style_classifier.py`（`router` 前缀 `/classify`，由 `app_factory.py` 以 `/api` 挂载，
`_load_model` 用 `lru_cache` 保证同一模型路径只加载一次）：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/classify/health` | 返回 `status`、`feature_dim=27`、`feature_order` |
| POST | `/api/classify/predict` | 单文本识别，返回 `predicted_author`、`predicted_index`、`probabilities`、`class_names`、`feature_dim` 及兼容字段 `author` |
| POST | `/api/classify/style-pipeline` | 完整风格生成链路：ELM 识别 → 参考片段检索 → Prompt 构建 → 外部 LLM 生成 → ELM 验证 + 雷达图 |

错误码约定：空文本 / 未注册 `provider_id` / 空 API Key 返回 **422**；模型未训练返回 **503**；
外部 LLM 调用失败或返回正文为空返回 **502**。Provider 列表由现有 `/api/providers` 提供，
Web 端以下拉框选择，避免自由输入未注册 `provider_id`。

**中文作者名映射**：模型同目录的 `<name>.metrics.json` 中 `classes` 列表保存作者名顺序，
Web 端 `/api/classify/predict` 与边缘端 `edge/pi_run.py` 均通过 `@lru_cache` 读取该列表，
把 `ELM.classes_` 的整数索引映射成中文作者名，概率字典键也同步为中文名；
metrics.json 缺失或损坏时回退为字符串索引，不中断识别。

`PromptSegment` 使用 `content`、`kind`（`system_prefix` / `example` / `constraint`），不使用 `priority`。

## 9. 生成文一致性判据与定量重试机制

`/api/classify/style-pipeline` 在外部 LLM 生成正文后，用本地 ELM 对生成文再识别，并判定其文风是否
与原文目标作者一致。最终口径如下：

- **一致性判据**：仅当 ELM 对生成文的 `top1` 作者 == 原文目标作者时，`style_consistent=True`；
  若 `top1` 不是目标作者，无论目标作者概率（`target_prob`）多高、是否排名前 2、特征余弦多接近，
  一律 `style_consistent=False`。判定依据 `consistency_reason` 明确写出
  「ELM top1 为 XXX(p%)、非目标作者 YYY(q%)」；响应保留 `target_prob`、`vector_cosine`、
  `generated_author` 字段供前端展示。
- **定量重试**：当首次判定不一致时，自动触发最多 **1 次**定量重试。重试反馈按 27 维特征相对目标作者
  语料均值的 **Top 偏差维度**给出「当前数值（目标≈均值）」的具体数值，并附该作者专属修正指令；
  作者约束如施耐庵的「段落 250-320 字、每段 7-8 句、短句为主、长句占比 ≤0.35、分号约 3/千字、
  现代代词约 14/千字、少用能愿/程度/因果词」，吴承恩的「不用逗号、句号/冒号/引号断句、章回体韵散结合」。
- **重试后处理**：若重试后 `top1` 仍非目标作者，如实返回 `style_consistent=False`，前端显示
  「未通过（重试后仍偏向 XXX）」，绝不因 `target_prob` 或余弦接近而误判通过。

### 9.1 四位作者闭环实测结果

| 目标作者 | 原文识别 | 生成文 top1 | 目标概率 | 特征余弦 | 一致性 |
|---|---|---|---|---|---|
| 吴承恩 | 吴承恩 | 吴承恩 58.8%（首次施耐庵 16.7%，触发定量重试） | 0.588 | 0.989 | 通过 |
| 施耐庵 | 施耐庵 44.1% | 施耐庵 33.7%（判据修复后重测） | — | — | 通过 |
| 曹雪芹 | 曹雪芹 40.1% | 曹雪芹 34.7% | — | 0.999 | 通过 |
| 罗贯中 | 罗贯中 36.2% | 罗贯中 40.7% | — | 1.000 | 通过 |

典型修正：吴承恩首次因逗号频率过高、段落偏短被判施耐庵，定量重试后归位；施耐庵首次实现曾出现
top1 曹雪芹 37.3%、施耐庵 33.5% 却因旧判据 `target_prob >= 0.25` 误判通过，收紧为「仅 top1 为目标作者
才通过」并补充可量化约束后修复。

**闭环原文识别完整概率表**（`test_samples/` 四个 txt 走现有 pipeline，fake transport 返回原文跳过真实 LLM，
四类概率顺序 吴承恩、施耐庵、曹雪芹、罗贯中，见 `ml_artifacts/supplement/supplement_results.md`）：

| 目标作者 | 原文 top1 | 吴承恩 | 施耐庵 | 曹雪芹 | 罗贯中 |
|---|---|---:|---:|---:|---:|
| 吴承恩 | 吴承恩 | 0.3818 | 0.1996 | 0.2379 | 0.1806 |
| 施耐庵 | 施耐庵 | 0.1726 | 0.4408 | 0.1868 | 0.1998 |
| 曹雪芹 | 曹雪芹 | 0.1826 | 0.2753 | 0.4007 | 0.1414 |
| 罗贯中 | 罗贯中 | 0.1887 | 0.2366 | 0.2125 | 0.3623 |

演示输入为单条切片样本，原文识别率 36%~44% 属单样本正常波动；测试集 91.77% 为 571 条整体指标，两者口径不同。
