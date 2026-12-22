"""ELM 文风分类器评估脚本：加载模型与指标，重评测试集并生成图表。"""
from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from backend.ml.artifacts import ArtifactStore
from backend.ml.dataset import slice_author_corpus, stratified_split, vectorize_samples
from backend.ml.features_vec import vectorize
from backend.ml.train_elm import classification_metrics, load_author_corpus


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估已保存的 ELM 文风分类器")
    parser.add_argument("--corpus-dir", required=True, help="多作者语料目录")
    parser.add_argument("--name", default="style_elm", help="模型与指标文件名")
    parser.add_argument("--artifacts-dir", default=None, help="ArtifactStore 根目录")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="测试划分比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--target-chars", type=int, default=800, help="切片目标字符数")
    parser.add_argument("--min-chars", type=int, default=200, help="切片最小字符数")
    parser.add_argument("--original", default=None, help="原文文本（用于雷达图）")
    parser.add_argument("--generated", default=None, help="生成文文本（用于雷达图）")
    return parser.parse_args(argv)


def _radar_pair(args: argparse.Namespace, test_samples: Sequence):
    """确定雷达图的两段文本：优先命令行输入，否则取测试集两个不同标签样本。"""
    if args.original and args.generated:
        return vectorize(args.original), vectorize(args.generated), "原文", "生成文"
    first = test_samples[0]
    other = next((item for item in test_samples if item.label != first.label), None)
    second = other or (test_samples[-1] if len(test_samples) > 1 else first)
    return (
        vectorize(first.text),
        vectorize(second.text),
        f"样本A({first.label})",
        f"样本B({second.label})",
    )


def evaluate(args: argparse.Namespace) -> dict:
    """在测试集上重新评估，返回摘要并生成图表。"""
    store = ArtifactStore(args.artifacts_dir) if args.artifacts_dir else ArtifactStore()
    saved = store.load_metrics(args.name)
    model = store.load_model(args.name)

    authors = load_author_corpus(args.corpus_dir)
    samples = slice_author_corpus(
        authors,
        target_chars=saved.get("target_chars", args.target_chars),
        min_chars=saved.get("min_chars", args.min_chars),
    )
    _, test_samples = stratified_split(
        samples,
        train_ratio=saved.get("train_ratio", args.train_ratio),
        seed=saved.get("seed", args.seed),
    )
    X_test, y_test, encoder = vectorize_samples(test_samples)
    if encoder.classes_ != saved.get("classes"):
        raise ValueError("当前语料类别与训练时不一致，请确认使用同一语料目录")

    y_pred = model.predict(X_test)
    report = classification_metrics(y_test, y_pred, encoder.classes_)
    summary: dict = {
        "name": args.name,
        "n_test": len(test_samples),
        "accuracy": report["accuracy"],
        "macro_f1": report["macro_f1"],
        "weighted_f1": report["weighted_f1"],
        "confusion_matrix": report["confusion_matrix"],
        "saved_accuracy": saved.get("test_accuracy"),
        "saved_macro_f1": saved.get("macro_f1"),
        "charts": {},
    }

    try:
        from backend.viz.charts import (
            default_report_dir,
            plot_confusion_matrix,
            plot_feature_distribution,
            plot_loss_curve,
            plot_style_radar,
        )

        report_dir = default_report_dir(store)
        summary["charts"]["confusion_matrix"] = str(
            plot_confusion_matrix(
                np.asarray(report["confusion_matrix"]),
                encoder.classes_,
                report_dir / f"{args.name}_confusion_matrix.png",
            )
        )
        summary["charts"]["feature_distribution"] = str(
            plot_feature_distribution(X_test, report_dir / f"{args.name}_feature_distribution.png")
        )
        left, right, left_label, right_label = _radar_pair(args, test_samples)
        summary["charts"]["style_radar"] = str(
            plot_style_radar(
                left,
                right,
                report_dir / f"{args.name}_style_radar.png",
                original_label=left_label,
                generated_label=right_label,
            )
        )
        train_loss = saved.get("lstm_train_loss")
        if train_loss:
            summary["charts"]["loss_curve"] = str(
                plot_loss_curve(
                    train_loss,
                    saved.get("lstm_val_loss"),
                    report_dir / f"{args.name}_loss_curve.png",
                )
            )
        else:
            print("[跳过] 当前仅实现 ELM，无 LSTM 损失曲线可绘制。")
    except RuntimeError as exc:
        print(f"[跳过图表] {exc}")

    return summary


def main(argv: Sequence[str] | None = None) -> None:
    """命令行入口：打印评估摘要。"""
    summary = evaluate(parse_args(argv))
    print(f"模型: {summary['name']}  测试样本数: {summary['n_test']}")
    print(f"测试集准确率: {summary['accuracy']:.4f}  (训练时: {summary['saved_accuracy']})")
    print(f"宏平均 F1: {summary['macro_f1']:.4f}  (训练时: {summary['saved_macro_f1']})")
    print(f"加权 F1: {summary['weighted_f1']:.4f}")
    print("混淆矩阵(行=真实, 列=预测):")
    for row in summary["confusion_matrix"]:
        print("  ", row)
    print("图表:", summary["charts"] or "未生成")


if __name__ == "__main__":  # pragma: no cover
    main()
