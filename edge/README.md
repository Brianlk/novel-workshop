# 边缘端部署（树莓派）

`edge/pi_run.py` 在树莓派上离线运行 ELM 文风识别：只依赖 NumPy，不依赖 PyTorch、ONNX 或 FastAPI。
模型由主机端训练导出为 `.npz`，拷贝到树莓派后无需联网即可完成推理。

## 依赖与文件

- Python 3（树莓派 OS 自带）+ `numpy`（`pip install numpy`）。
- 27 维特征口径直接复用训练端 `backend.ml.features_vec`，因此需随程序携带以下纯 Python 文件
  （保持目录结构，并在各包目录放置 `__init__.py`）：
  - `backend/ml/features_vec.py`
  - `backend/ml/elm.py`
  - `backend/services/style_engine/features.py`
- 训练端导出的 ELM 模型：`ml_artifacts/style_elm.npz`（由 `python -m backend.ml.train_elm` 生成）。

`ELM.load` 会校验模型内的 `feature_order` 与 `feature_version`，与训练端不一致时直接拒绝加载，
确保边缘端与主机端特征口径严格一致。

## 部署步骤

1. 在主机端训练并导出模型：
   ```bat
   python -m backend.ml.train_elm --corpus-dir <多作者语料目录> --artifacts-dir ml_artifacts
   ```
2. 在树莓派上安装依赖：
   ```bash
   pip install numpy
   ```
3. 拷贝 `edge/pi_run.py`、上述 `backend/` 模块与 `style_elm.npz` 到树莓派，保持相对路径。
4. 运行识别：
   ```bash
   python -m edge.pi_run --model path/to/style_elm.npz --text "天空阴沉，他感到压力。"
   ```
   如需脚本解析，可加 `--json` 输出结构化结果。

## 运行示例

```
预测作者: 1
概率分布:
  0: 0.021384
  1: 0.978616
推理耗时: 0.412 ms (27 维特征)
```

输出包含：预测作者、各类别概率分布、推理耗时（毫秒，含向量化与前向计算）及特征维度 27。

## 与主机端的软硬件协同

- **主机端（训练/服务侧）**：负责多作者语料切片、27 维特征提取、文本扩增、ELM 伪逆解析训练、
  指标计算与模型导出；同时通过 FastAPI 提供 `/api/classify/*` 接口与 Web 演示页，
  并调用外部 LLM 完成文风生成。
- **边缘端（树莓派侧）**：仅加载导出的 `.npz` 模型做本地文风识别，输出作者、概率分布与推理耗时，
  全程离线、无需 GPU 与外部网络；识别结果可回传主机或与生成文本做一致性验证。
- **职责边界**：外部 LLM 只负责按参考文风生成正文，作者归属识别与生成文风验证由本地 ELM 完成
  （主机端与树莓派端共用同一模型与特征口径）。这样把低算力、可解释的判别任务下沉到边缘，
  把高算力的生成任务保留在具备网络访问的主机端。
