"""ELM 参数寻优：按课程要求对隐层节点、扩增倍数、训练集比例做网格实验。

复用 backend.ml.train_elm 与 backend.ml.dataset 的语料读取、切片、划分、向量化与指标计算，
不重复实现；只计算指标并输出 CSV / Markdown / JSON 表格与三张曲线图，不保存或覆盖主模型。
matplotlib 采用延迟导入，未安装时跳过绘图并给出提示，不影响表格输出。
"""
from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from backend.ml.dataset import LabeledSample, slice_author_corpus, stratified_split, vectorize_samples
from backend.ml.elm import ELM
from backend.ml.train_elm import (
    augment_training_samples,
    classification_metrics,
    load_author_corpus,
)

BASE_PARAMS: dict[str, Any] = {
    "hidden": 128,
    "augment_times": 1,
    "train_ratio": 0.8,
    "seed": 42,
    "target_chars": 800,
    "min_chars": 200,
}

PARAM_GRID: dict[str, list[Any]] = {
    "hidden": [64, 128, 256, 512],
    "augment_times": [0, 1, 2],
    "train_ratio": [0.6, 0.7, 0.8],
}

_PARAM_LABELS = {
    "hidden": "隐层节点数",
    "augment_times": "扩增倍数",
    "train_ratio": "训练集比例",
}

_PLOT_SUFFIX = {
    "hidden": "hidden",
    "augment_times": "augment",
    "train_ratio": "train_ratio",
}

_CSV_FIELDS = (
    "param",
    "param_label",
    "param_value",
    "hidden",
    "augment_times",
    "train_ratio",
    "train_accuracy",
    "test_accuracy",
    "macro_f1",
    "weighted_f1",
)

__all__ = [
    "BASE_PARAMS",
    "PARAM_GRID",
    "build_trials",
    "main",
    "parse_args",
    "plot_curves",
    "run_sweep",
    "run_trial",
    "write_tables",
]


def _plt():
    """延迟导入 matplotlib 并配置中文字体；未安装时抛 RuntimeError。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib 未安装，请先安装 requirements-ml.txt 中的依赖") from exc
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def build_trials(seed: int = 42, base: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """按参数网格构造实验配置列表；每组固定其余基础参数。"""
    params = dict(base or BASE_PARAMS)
    params["seed"] = seed
    trials: list[dict[str, Any]] = []
    for param, values in PARAM_GRID.items():
        for value in values:
            config = dict(params)
            config[param] = value
            trials.append({"param": param, "param_value": value, "params": config})
    return trials


def run_trial(samples: Sequence[LabeledSample], params: dict[str, Any]) -> dict[str, Any]:
    """执行单次训练并返回指标字典（不保存模型）。"""
    train_samples, test_samples = stratified_split(
        samples, train_ratio=float(params["train_ratio"]), seed=int(params["seed"])
    )
    if not test_samples:
        raise ValueError("测试集为空，请增加语料或提高 train_ratio")
    train_samples = augment_training_samples(
        train_samples, int(params["augment_times"]), int(params["seed"])
    )

    X_train, y_train, encoder = vectorize_samples(train_samples)
    X_test, y_test, _ = vectorize_samples(test_samples, encoder=encoder)
    model = ELM(n_hidden=int(params["hidden"]), seed=int(params["seed"])).fit(X_train, y_train)

    train_report = classification_metrics(y_train, model.predict(X_train), encoder.classes_)
    test_report = classification_metrics(y_test, model.predict(X_test), encoder.classes_)
    return {
        "train_accuracy": train_report["accuracy"],
        "test_accuracy": test_report["accuracy"],
        "macro_f1": test_report["macro_f1"],
        "weighted_f1": test_report["weighted_f1"],
    }


def run_sweep(
    corpus_dir: str | Path, out_dir: str | Path = "ml_artifacts/sweep", seed: int = 42
) -> list[dict[str, Any]]:
    """执行完整参数寻优，写出表格与曲线图，返回全部实验行。"""
    authors = load_author_corpus(corpus_dir)
    params = dict(BASE_PARAMS)
    params["seed"] = seed
    samples = slice_author_corpus(
        authors, target_chars=params["target_chars"], min_chars=params["min_chars"]
    )
    if len(samples) < 2:
        raise ValueError("有效样本不足 2 条，请提供更长的语料")

    rows: list[dict[str, Any]] = []
    for trial in build_trials(seed, params):
        config = trial["params"]
        metrics = run_trial(samples, config)
        rows.append(
            {
                "param": trial["param"],
                "param_label": _PARAM_LABELS[trial["param"]],
                "param_value": trial["param_value"],
                "hidden": config["hidden"],
                "augment_times": config["augment_times"],
                "train_ratio": config["train_ratio"],
                **metrics,
            }
        )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_tables(rows, out)
    plot_curves(rows, out)
    return rows


def write_tables(rows: Sequence[dict[str, Any]], out_dir: str | Path) -> tuple[Path, Path, Path]:
    """写出 sweep_results.csv / .md / .json，返回三个文件路径。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / "sweep_results.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in _CSV_FIELDS})

    md_path = out / "sweep_results.md"
    lines = [
        "# ELM 参数寻优结果",
        "",
        "| 参数名 | 参数值 | 训练集准确率 | 测试集准确率 | 宏平均 F1 | 加权 F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['param_label']} | {row['param_value']} | "
            f"{row['train_accuracy']:.6f} | {row['test_accuracy']:.6f} | "
            f"{row['macro_f1']:.6f} | {row['weighted_f1']:.6f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    json_path = out / "sweep_results.json"
    json_path.write_text(json.dumps(list(rows), ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path, md_path, json_path


def plot_curves(
    rows: Sequence[dict[str, Any]], out_dir: str | Path
) -> dict[str, Path | None]:
    """按三组参数绘制测试准确率与宏平均 F1 曲线；缺 matplotlib 时优雅跳过。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        plt = _plt()
    except RuntimeError as exc:
        print(f"[跳过图表] {exc}")
        return {param: None for param in PARAM_GRID}

    paths: dict[str, Path | None] = {}
    for param in PARAM_GRID:
        subset = sorted(
            (row for row in rows if row["param"] == param),
            key=lambda row: float(row["param_value"]),
        )
        if not subset:
            paths[param] = None
            continue
        x = [row["param_value"] for row in subset]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(x, [row["test_accuracy"] for row in subset], marker="o", label="测试集准确率")
        ax.plot(x, [row["macro_f1"] for row in subset], marker="s", label="宏平均 F1")
        ax.set_xlabel(_PARAM_LABELS[param])
        ax.set_ylabel("指标值")
        ax.set_title(f"{_PARAM_LABELS[param]} 对文风识别效果的影响")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()
        target = out / f"sweep_{_PLOT_SUFFIX[param]}.png"
        fig.savefig(target, bbox_inches="tight", dpi=150)
        plt.close(fig)
        paths[param] = target
    return paths


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ELM 文风分类器参数寻优")
    parser.add_argument("--corpus-dir", required=True, help="多作者语料目录")
    parser.add_argument("--out-dir", default="ml_artifacts/sweep", help="结果输出目录")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    rows = run_sweep(args.corpus_dir, args.out_dir, args.seed)
    print(f"完成 {len(rows)} 组实验，结果已写入 {args.out_dir}")
    for row in rows:
        print(
            f"  {row['param_label']}={row['param_value']}  "
            f"训练集准确率={row['train_accuracy']:.4f}  "
            f"测试集准确率={row['test_accuracy']:.4f}  "
            f"宏平均 F1={row['macro_f1']:.4f}  "
            f"加权 F1={row['weighted_f1']:.4f}"
        )


if __name__ == "__main__":  # pragma: no cover
    main()
