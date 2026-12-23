"""树莓派边缘端文风识别：仅依赖 NumPy，加载 ELM 模型并输出预测作者、概率分布与推理耗时。

第三方依赖只有 NumPy；27 维特征口径直接复用训练端 backend.ml.features_vec
（FEATURE_ORDER / FEATURE_VERSION / vectorize），与训练、推理、Web 三方完全一致，
模型加载时由 ELM.load 自动校验特征顺序与版本。部署时需随程序携带 backend/ml 与
backend/services/style_engine/features.py（均为纯 Python + NumPy 实现）。

作者名来自模型同目录的 <name>.metrics.json 中的 classes 列表（与 ELM.classes_ 整数索引
一一对应）；若该文件缺失或 classes 无效，则回退显示类别编号，不影响推理。
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from backend.ml.elm import ELM
from backend.ml.features_vec import FEATURE_DIM, FEATURE_ORDER, FEATURE_VERSION, vectorize

__all__ = [
    "FEATURE_DIM",
    "FEATURE_ORDER",
    "FEATURE_VERSION",
    "infer",
    "load_class_names",
    "load_model",
    "predict_author",
]


def load_model(path: str | Path) -> ELM:
    """加载 .npz 格式的 ELM 模型；特征顺序或版本不一致时拒绝加载。"""
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    return ELM.load(model_path)


def load_class_names(path: str | Path) -> list[str] | None:
    """读取模型同目录的 <stem>.metrics.json 中的 classes，用于把类别索引映射成作者名。

    文件不存在、JSON 损坏或 classes 缺失/为空时返回 None（调用方回退显示类别编号）。
    """
    model_path = Path(path)
    metrics_path = model_path.with_name(f"{model_path.stem}.metrics.json")
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    classes = data.get("classes")
    if not isinstance(classes, list) or not classes:
        return None
    return [str(name) for name in classes]


def _display_names(classes: Sequence, class_names: Sequence[str] | None) -> list[str]:
    """按 ELM.classes_ 顺序给出展示名称；名称不足时回退类别编号。"""
    if class_names and len(class_names) >= len(classes):
        return [str(class_names[index]) for index in range(len(classes))]
    return [str(item) for item in classes]


def infer(model: ELM, text: str, class_names: Sequence[str] | None = None) -> dict:
    """对单段文本做文风识别，返回作者、概率分布、推理耗时(ms)与特征维度。"""
    start = time.perf_counter()
    vector = np.asarray(vectorize(text), dtype=np.float64).reshape(1, FEATURE_DIM)
    label = int(model.predict(vector)[0])
    probabilities = model.predict_proba(vector)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    classes = list(model.classes_) if model.classes_ is not None else [label]
    names = _display_names(classes, class_names)
    author = names[classes.index(label)] if label in classes else str(label)
    distribution = {
        name: round(float(score), 6) for name, score in zip(names, probabilities)
    }
    return {
        "author": author,
        "probabilities": distribution,
        "elapsed_ms": round(elapsed_ms, 3),
        "feature_dim": FEATURE_DIM,
    }


def predict_author(model_path: str | Path, text: str) -> dict:
    """加载模型与作者名表并完成一次识别的便捷入口。"""
    model = load_model(model_path)
    return infer(model, text, class_names=load_class_names(model_path))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="树莓派边缘端 ELM 文风识别")
    parser.add_argument("--model", required=True, help="训练得到的 ELM 模型路径（.npz）")
    parser.add_argument("--text", required=True, help="待识别的中文文本")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    result = predict_author(args.model, args.text)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"预测作者: {result['author']}")
        print("概率分布:")
        for name, score in result["probabilities"].items():
            print(f"  {name}: {score:.6f}")
        print(f"推理耗时: {result['elapsed_ms']:.3f} ms (27 维特征)")


if __name__ == "__main__":  # pragma: no cover
    main()
