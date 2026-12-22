"""极限学习机（ELM）纯 NumPy 实现：随机隐层 + Sigmoid + 伪逆输出权重。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.ml.features_vec import FEATURE_ORDER, FEATURE_VERSION

_NO_SEED = -1


class ELM:
    """单隐层前馈网络，输出权重用 Moore-Penrose 伪逆闭式求解。"""

    def __init__(self, n_hidden: int = 64, seed: int | None = None):
        if n_hidden <= 0:
            raise ValueError("n_hidden 必须为正整数")
        self.n_hidden = n_hidden
        self.seed = seed
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.beta: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> ELM:
        """训练模型。y 为一维类别标签或二维 one-hot。"""
        features = np.asarray(X, dtype=np.float64)
        labels = np.asarray(y)
        if features.ndim != 2:
            raise ValueError("X 必须是形状为 (N, D) 的二维矩阵")
        if labels.ndim == 2:
            labels = np.argmax(labels, axis=1)
        labels = labels.astype(np.int64).ravel()
        if len(labels) != features.shape[0]:
            raise ValueError("X 与 y 的样本数不一致")

        classes = np.unique(labels)
        self.classes_ = classes
        target = np.zeros((len(labels), len(classes)), dtype=np.float64)
        target[np.arange(len(labels)), np.searchsorted(classes, labels)] = 1.0

        rng = np.random.default_rng(self.seed)
        self.W = rng.uniform(-1.0, 1.0, size=(features.shape[1], self.n_hidden))
        self.b = rng.uniform(-1.0, 1.0, size=(1, self.n_hidden))
        hidden = self._hidden(features)
        self.beta = np.linalg.pinv(hidden) @ target
        return self

    def _hidden(self, features: np.ndarray) -> np.ndarray:
        z = features @ self.W + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))

    def _check_fitted(self) -> None:
        if self.W is None or self.b is None or self.beta is None or self.classes_ is None:
            raise RuntimeError("模型尚未训练，请先调用 fit 或 load")

    def _scores(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != self.W.shape[0]:
            raise ValueError(f"X 的特征维度必须为 {self.W.shape[0]}")
        return self._hidden(features) @ self.beta

    def predict(self, X: np.ndarray) -> np.ndarray:
        """返回每个样本的类别标签（整数）。"""
        scores = self._scores(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """返回形状为 (N, C) 的 softmax 概率。"""
        scores = self._scores(X)
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / np.sum(exp, axis=1, keepdims=True)

    def save(self, path: str | Path) -> Path:
        """保存模型参数到 .npz 文件，返回实际写入路径。"""
        self._check_fitted()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            W=self.W,
            b=self.b,
            beta=self.beta,
            classes=self.classes_,
            n_hidden=np.array(self.n_hidden),
            seed=np.array(self.seed if self.seed is not None else _NO_SEED),
            feature_order=np.asarray(FEATURE_ORDER),
            feature_version=np.array(FEATURE_VERSION),
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> ELM:
        """从 .npz 文件加载模型；特征顺序不一致时拒绝加载。"""
        with np.load(Path(path), allow_pickle=False) as data:
            stored_order = tuple(str(item) for item in data["feature_order"])
            if stored_order != FEATURE_ORDER:
                raise ValueError("模型特征顺序与当前 FEATURE_ORDER 不一致，请重新训练")
            stored_version = int(data["feature_version"])
            if stored_version != FEATURE_VERSION:
                raise ValueError(f"模型特征版本 {stored_version} 与当前 {FEATURE_VERSION} 不一致")
            seed = int(data["seed"])
            model = cls(n_hidden=int(data["n_hidden"]), seed=None if seed == _NO_SEED else seed)
            model.W = data["W"].copy()
            model.b = data["b"].copy()
            model.beta = data["beta"].copy()
            model.classes_ = data["classes"].copy()
        return model
