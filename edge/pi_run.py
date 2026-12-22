"""树莓派边缘端文风识别：仅依赖 NumPy，加载 ELM 模型并输出预测作者、概率分布与推理耗时。

第三方依赖只有 NumPy；27 维特征口径直接复用训练端 backend.ml.features_vec
（FEATURE_ORDER / FEATURE_VERSION / vectorize），与训练、推理、Web 三方完全一致，
模型加载时由 ELM.load 自动校验特征顺序与版本。部署时需随程序携带 backend/ml 与
backend/services/style_engine/features.py（均为纯 Python + NumPy 实现）。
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

__all__ = ["FEATURE_DIM", "FEATURE_ORDER", "FEATURE_VERSION", "infer", "load_model", "predict_author"]


def load_model(path: str | Path) -> ELM:
    """加载 .npz 格式的 ELM 模型；特征顺序或版本不一致时拒绝加载。"""
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    return ELM.load(model_path)


def infer(model: ELM, text: str) -> dict:
    """对单段文本做文风识别，返回作者、概率分布、推理耗时(ms)与特征维度。"""
    start = time.perf_counter()
    vector = np.asarray(vectorize(text), dtype=np.float64).reshape(1, FEATURE_DIM)
    author = str(model.predict(vector)[0])
    probabilities = model.predict_proba(vector)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    classes = model.classes_ if model.classes_ is not None else []
    distribution = {
        str(name): round(float(score), 6) for name, score in zip(classes, probabilities)
    }
    return {
        "author": author,
        "probabilities": distribution,
        "elapsed_ms": round(elapsed_ms, 3),
        "feature_dim": FEATURE_DIM,
    }


def predict_author(model_path: str | Path, text: str) -> dict:
    """加载模型并完成一次识别的便捷入口。"""
    return infer(load_model(model_path), text)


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
