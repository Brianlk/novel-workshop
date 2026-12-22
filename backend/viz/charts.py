"""文风分类可视化图表，图片统一保存到 ArtifactStore 的 reports 子目录。

matplotlib 在函数内部延迟导入：未安装时模块仍可导入，调用绘图函数会给出明确错误。
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from backend.ml.artifacts import ArtifactStore
from backend.ml.features_vec import FEATURE_DIM, FEATURE_ORDER

_REPORT_SUBDIR = "reports"
_RADAR_GROUPS = ("rhythm", "punct", "func", "dialogue")
_RADAR_LABELS = {"rhythm": "节奏", "punct": "标点", "func": "功能词", "dialogue": "对白"}

__all__ = [
    "default_report_dir",
    "plot_confusion_matrix",
    "plot_feature_distribution",
    "plot_loss_curve",
    "plot_style_radar",
]


def default_report_dir(store: ArtifactStore | None = None) -> Path:
    """返回 ArtifactStore 下的 reports 目录并按需创建。"""
    active = store or ArtifactStore()
    path = active.base_dir / _REPORT_SUBDIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _plt():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib 未安装，请先安装 requirements-ml.txt 中的依赖") from exc
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _finish(plt, path: str | Path, fig) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return target


def plot_confusion_matrix(
    confusion: np.ndarray, labels: Sequence[str], path: str | Path, title: str = "混淆矩阵"
) -> Path:
    """绘制混淆矩阵热力图并返回图片路径。"""
    plt = _plt()
    matrix = np.asarray(confusion)
    fig, ax = plt.subplots(figsize=(max(4, len(labels) * 1.4), max(3, len(labels) * 1.2)))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )
    fig.colorbar(image, ax=ax)
    return _finish(plt, path, fig)


def plot_feature_distribution(
    vectors: np.ndarray, path: str | Path, title: str = "特征分布直方图", max_features: int = 12
) -> Path:
    """绘制方差最大的若干维特征直方图，特征名取自 FEATURE_ORDER。"""
    plt = _plt()
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_DIM:
        raise ValueError(f"特征矩阵列数必须为 {FEATURE_DIM}")
    indices = np.argsort(matrix.var(axis=0))[::-1][:max_features]
    cols = 3
    rows = (len(indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.6 * rows))
    flat = np.atleast_1d(axes).ravel()
    for axis in flat:
        axis.axis("off")
    for axis, index in zip(flat, indices):
        axis.axis("on")
        axis.hist(matrix[:, index], bins=15, color="#4C78A8", edgecolor="white")
        axis.set_title(FEATURE_ORDER[int(index)], fontsize=8)
        axis.tick_params(labelsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    return _finish(plt, path, fig)


def _group_vector(vector: np.ndarray) -> np.ndarray:
    """按 FEATURE_ORDER 的名称前缀把 27 维聚合为 4 个语义组。"""
    values = np.asarray(vector, dtype=np.float64)
    result = []
    for group in _RADAR_GROUPS:
        indices = [i for i, key in enumerate(FEATURE_ORDER) if key.split(".")[0] == group]
        result.append(float(np.mean(values[indices])) if indices else 0.0)
    return np.asarray(result, dtype=np.float64)


def plot_style_radar(
    original: np.ndarray,
    generated: np.ndarray,
    path: str | Path,
    original_label: str = "原文",
    generated_label: str = "生成文",
    title: str = "文风雷达图",
) -> Path:
    """绘制原文与生成文的文风雷达图（四组语义维度归一化后对比）。"""
    plt = _plt()
    left = _group_vector(original)
    right = _group_vector(generated)
    scale = np.maximum(np.maximum(np.abs(left), np.abs(right)), 1e-9)
    left, right = left / scale, right / scale
    angles = np.linspace(0, 2 * np.pi, len(_RADAR_GROUPS), endpoint=False).tolist()
    angles += angles[:1]
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, polar=True)
    for values, label in ((left, original_label), (right, generated_label)):
        closed = values.tolist() + [values[0]]
        ax.plot(angles, closed, label=label)
        ax.fill(angles, closed, alpha=0.2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([_RADAR_LABELS[group] for group in _RADAR_GROUPS])
    ax.legend(loc="upper right")
    ax.set_title(title)
    return _finish(plt, path, fig)


def plot_loss_curve(
    train_loss: Sequence[float],
    val_loss: Sequence[float] | None = None,
    path: str | Path = "loss_curve.png",
    title: str = "损失曲线",
) -> Path:
    """绘制训练/验证损失曲线，供可选 LSTM 对比使用。"""
    plt = _plt()
    train = np.asarray(train_loss, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(train) + 1), train, marker="o", label="训练损失")
    if val_loss:
        valid = np.asarray(val_loss, dtype=np.float64)
        ax.plot(np.arange(1, len(valid) + 1), valid, marker="s", label="验证损失")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    return _finish(plt, path, fig)
