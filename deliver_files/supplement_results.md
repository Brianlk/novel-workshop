# ELM 文风分类器补充实验报告

复用现有 `sweep_params.run_trial`、`train_elm.load_author_corpus`、`dataset` 与 `style_classifier.style_pipeline` 逻辑，不修改训练/推理代码，不覆盖主模型，不触碰真实数据库与 API Key。

## 1. hidden=512 参数复验与 hidden=1024

| 参数 | 取值 | hidden | augment_times | train_ratio | seed | 训练集准确率 | 测试集准确率 | 宏平均 F1 | 加权 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| augment_times | 0 | 512 | 0 | 0.8 | 42 | 0.946124 | 0.914186 | 0.913175 | 0.914832 |
| augment_times | 1 | 512 | 1 | 0.8 | 42 | 0.945905 | 0.917688 | 0.917089 | 0.917971 |
| augment_times | 2 | 512 | 2 | 0.8 | 42 | 0.944809 | 0.924694 | 0.923932 | 0.924790 |
| train_ratio | 0.6 | 512 | 1 | 0.6 | 42 | 0.948598 | 0.888792 | 0.890589 | 0.888489 |
| train_ratio | 0.7 | 512 | 1 | 0.7 | 42 | 0.947948 | 0.903037 | 0.903529 | 0.902715 |
| train_ratio | 0.8 | 512 | 1 | 0.8 | 42 | 0.945905 | 0.917688 | 0.917089 | 0.917971 |
| hidden | 1024 | 1024 | 1 | 0.8 | 42 | 0.973062 | 0.879159 | 0.880140 | 0.879519 |

## 2. 最优参数多种子复验（hidden=512, augment_times=1, train_ratio=0.8）

| seed | 测试集准确率 | 宏平均 F1 |
|---:|---:|---:|
| 42 | 0.917688 | 0.917089 |
| 1 | 0.907180 | 0.906773 |
| 2 | 0.884413 | 0.887879 |
| 3 | 0.893170 | 0.893520 |
| 4 | 0.896673 | 0.898824 |

- 测试集准确率：0.899825 ± 0.012893（均值 ± 样本标准差）
- 宏平均 F1：0.900817 ± 0.011455（均值 ± 样本标准差）

## 3. 扩增算法说明

- 原始样本 2854 条；8:2 分层划分后原始训练集 2283 条、测试集 571 条。
- 扩增倍数=1 后训练集 4566 条（2 倍），测试集仍为 571 条。
- augment_text(text, rng, synonym_rate=0.1, shuffle=True)
- synonym_replace：以 rate=0.1 概率把 _SYNONYMS 中 10 组词替换为同义词（如高兴→喜悦、忽然→骤然）
- shuffle_sentences：按中文句末标点 [。！？!?；;]+ 切分后随机重排句子并保留各句标点
- paraphrase_roundtrip = shuffle_sentences(synonym_replace(...))，离线不访问外部翻译接口
- perturb_features（特征层高斯扰动）在 augment_training_samples 中未被调用
- 调用处：backend/ml/train_elm.py:126 train_samples = augment_training_samples(train_samples, args.augment_times, args.seed)；位于 stratified_split 之后，仅作用于 train_samples，test_samples 未经过扩增。
- 结论：扩增倍数=1 表示对每条原始训练样本额外生成 1 条增强文本（训练集由 2283 条变为 4566 条，即 2 倍），只作用于训练集；测试集保持原始 571 条不变，故不存在测试集泄漏。

## 4. 四位作者闭环原文识别完整概率表

以 `test_samples/` 四个 txt 为输入，走现有 `/api/classify/style-pipeline` 逻辑，用 fake transport 返回输入原文跳过真实 LLM（生成文=原文，故 `vector_cosine=1.000`，`target_prob` 为原文对目标作者的概率）。

| 目标作者 | 原文 top1 | 吴承恩 | 施耐庵 | 曹雪芹 | 罗贯中 | target_prob | vector_cosine | 一致性 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 吴承恩 | 吴承恩 | 0.3818 | 0.1996 | 0.2379 | 0.1806 | 0.3818 | 1.0000 | 通过 |
| 施耐庵 | 施耐庵 | 0.1726 | 0.4408 | 0.1868 | 0.1998 | 0.4408 | 1.0000 | 通过 |
| 曹雪芹 | 曹雪芹 | 0.1826 | 0.2753 | 0.4007 | 0.1414 | 0.4007 | 1.0000 | 通过 |
| 罗贯中 | 罗贯中 | 0.1887 | 0.2366 | 0.2125 | 0.3623 | 0.3623 | 1.0000 | 通过 |

## 5. 模型体积与延迟口径

- 模型文件：`D:\FE-T\FE-T-main\ml_artifacts\style_elm.npz`，文件字节数 **136676** B，可训练参数量（W + b + beta）**16384**。

| 数组 | shape | dtype | 元素数 | 字节数 |
|---|---|---|---:|---:|
| `W` | [27, 512] | float64 | 13824 | 110592 |
| `b` | [1, 512] | float64 | 512 | 4096 |
| `beta` | [512, 4] | float64 | 2048 | 16384 |
| `classes` | [4] | int64 | 4 | 32 |
| `n_hidden` | [] | int64 | 1 | 8 |
| `seed` | [] | int64 | 1 | 8 |
| `feature_order` | [27] | <U33 | 27 | 3564 |
| `feature_version` | [] | int64 | 1 | 8 |

- edge/pi_run.py 实测单次耗时：1.787, 1.672, 1.518 ms，均值 1.659 ms。
- 口径说明：0.9 ms 口径来自 edge/pi_run.py 的 infer()：计时起点在 vectorize(text) 之前、终点在 model.predict + predict_proba 之后，即 CPU 上含 27 维特征提取 + ELM 前向推理的单次耗时，不含模型加载（load_model 在计时之外）、不含数据库与 LLM 调用。
