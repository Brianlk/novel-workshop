"""ELM 文风分类器训练脚本：语料切片、特征提取、训练与指标保存。"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from backend.ml.augmentation import augment_text
from backend.ml.artifacts import ArtifactStore
from backend.ml.dataset import LabeledSample, slice_author_corpus, stratified_split, vectorize_samples
from backend.ml.elm import ELM
from backend.ml.features_vec import FEATURE_DIM, FEATURE_ORDER, FEATURE_VERSION


def load_author_corpus(corpus_dir: str | Path) -> dict[str, str]:
    """读取语料目录：每个 .txt 文件或每个一级子目录视为一位作者。"""
    base = Path(corpus_dir)
    if not base.is_dir():
        raise ValueError(f"语料目录不存在或不是文件夹: {base}")
    authors: dict[str, str] = {}
    for path in sorted(base.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            authors[path.stem] = text
    for subdir in sorted(base.iterdir()):
        if not subdir.is_dir():
            continue
        parts = [p.read_text(encoding="utf-8").strip() for p in sorted(subdir.glob("*.txt"))]
        joined = "\n\n".join(part for part in parts if part)
        if joined:
            authors[subdir.name] = joined
    if not authors:
        raise ValueError(f"目录中未找到非空 .txt 语料: {base}")
    return authors


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """计算形状为 (C, C) 的混淆矩阵，行=真实类别，列=预测类别。"""
    true = np.asarray(y_true, dtype=np.int64).ravel()
    pred = np.asarray(y_pred, dtype=np.int64).ravel()
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for actual, guess in zip(true, pred):
        matrix[actual, guess] += 1
    return matrix


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> dict:
    """计算准确率、宏平均 F1、加权 F1、混淆矩阵与逐类指标。"""
    true = np.asarray(y_true, dtype=np.int64).ravel()
    pred = np.asarray(y_pred, dtype=np.int64).ravel()
    matrix = confusion_matrix(true, pred, len(class_names))
    per_class: dict[str, dict[str, float]] = {}
    f1_scores: list[float] = []
    supports: list[int] = []
    for index, name in enumerate(class_names):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        support = int(matrix[index, :].sum())
        per_class[name] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
        }
        f1_scores.append(f1)
        supports.append(support)
    total = int(matrix.sum())
    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    weight = float(np.sum(supports))
    weighted_f1 = float(np.dot(f1_scores, supports) / weight) if weight else 0.0
    return {
        "accuracy": round(float(np.trace(matrix) / total), 6) if total else 0.0,
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


def augment_training_samples(
    samples: Sequence[LabeledSample], times: int, seed: int
) -> list[LabeledSample]:
    """对训练集做文本扩增；times 为每条样本额外生成的条数。"""
    result = list(samples)
    if times <= 0:
        return result
    rng = np.random.default_rng(seed)
    for sample in samples:
        for _ in range(times):
            text = augment_text(sample.text, rng=rng)
            if text.strip():
                result.append(LabeledSample(text=text, label=sample.label))
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 ELM 文风分类器")
    parser.add_argument("--corpus-dir", required=True, help="多作者语料目录")
    parser.add_argument("--name", default="style_elm", help="模型与指标文件名")
    parser.add_argument("--artifacts-dir", default=None, help="ArtifactStore 根目录")
    parser.add_argument("--hidden", type=int, default=64, help="隐层节点数")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="训练集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--augment-times", type=int, default=0, help="每条样本的扩增倍数")
    parser.add_argument("--target-chars", type=int, default=800, help="切片目标字符数")
    parser.add_argument("--min-chars", type=int, default=200, help="切片最小字符数")
    return parser.parse_args(argv)


def train(args: argparse.Namespace) -> dict:
    """执行训练，返回指标字典并保存模型与 metrics.json。"""
    authors = load_author_corpus(args.corpus_dir)
    samples = slice_author_corpus(authors, target_chars=args.target_chars, min_chars=args.min_chars)
    if len(samples) < 2:
        raise ValueError("有效样本不足 2 条，请提供更长的语料")
    train_samples, test_samples = stratified_split(samples, train_ratio=args.train_ratio, seed=args.seed)
    if not test_samples:
        raise ValueError("测试集为空，请增加语料或降低 train-ratio")

    train_samples = augment_training_samples(train_samples, args.augment_times, args.seed)
    X_train, y_train, encoder = vectorize_samples(train_samples)
    X_test, y_test, _ = vectorize_samples(test_samples, encoder=encoder)

    model = ELM(n_hidden=args.hidden, seed=args.seed).fit(X_train, y_train)
    train_report = classification_metrics(y_train, model.predict(X_train), encoder.classes_)
    test_report = classification_metrics(y_test, model.predict(X_test), encoder.classes_)

    metrics: dict = {
        "model": "elm",
        "feature_version": FEATURE_VERSION,
        "feature_dim": FEATURE_DIM,
        "feature_order": list(FEATURE_ORDER),
        "n_hidden": args.hidden,
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "augment_times": args.augment_times,
        "target_chars": args.target_chars,
        "min_chars": args.min_chars,
        "classes": encoder.classes_,
        "n_samples": len(samples),
        "n_train": len(train_samples),
        "n_test": len(test_samples),
        "train_accuracy": train_report["accuracy"],
        "test_accuracy": test_report["accuracy"],
        "macro_f1": test_report["macro_f1"],
        "weighted_f1": test_report["weighted_f1"],
        "confusion_matrix": test_report["confusion_matrix"],
        "per_class": test_report["per_class"],
        "train_confusion_matrix": train_report["confusion_matrix"],
    }

    store = ArtifactStore(args.artifacts_dir) if args.artifacts_dir else ArtifactStore()
    try:
        from backend.viz.charts import default_report_dir, plot_confusion_matrix

        image = plot_confusion_matrix(
            np.asarray(metrics["confusion_matrix"]),
            encoder.classes_,
            default_report_dir(store) / f"{args.name}_confusion_matrix.png",
        )
        metrics["confusion_matrix_image"] = str(image)
    except RuntimeError as exc:
        print(f"[跳过图表] {exc}")

    store.save_model(model, metrics, name=args.name)
    return metrics


def main(argv: Sequence[str] | None = None) -> None:
    """命令行入口：打印训练结果摘要。"""
    metrics = train(parse_args(argv))
    print(f"训练/测试样本数: {metrics['n_train']} / {metrics['n_test']}")
    print(f"训练集准确率: {metrics['train_accuracy']:.4f}")
    print(f"测试集准确率: {metrics['test_accuracy']:.4f}")
    print(f"宏平均 F1: {metrics['macro_f1']:.4f}")
    print(f"加权 F1: {metrics['weighted_f1']:.4f}")
    print("混淆矩阵(行=真实, 列=预测):")
    for row in metrics["confusion_matrix"]:
        print("  ", row)


if __name__ == "__main__":  # pragma: no cover
    main()
