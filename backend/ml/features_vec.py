"""27 维文风特征向量化：训练、推理、Web 三方共享同一特征顺序。

FEATURE_ORDER 严格按 backend.services.style_engine.features.StyleAnalyzer.analyze()
的字典插入顺序枚举，共 27 维。analyze() 对极短/空文本可能省略部分键，向量化时统一补 0。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from backend.services.style_engine.features import FEATURE_VERSION, StyleAnalyzer

FEATURE_ORDER: tuple[str, ...] = (
    "rhythm.sentence_len_mean",
    "rhythm.sentence_len_std",
    "rhythm.sentence_len_cv",
    "rhythm.short_ratio",
    "rhythm.long_ratio",
    "rhythm.para_len_mean",
    "rhythm.para_len_cv",
    "rhythm.single_sentence_para_ratio",
    "rhythm.sentences_per_para",
    "punct.comma_k",
    "punct.period_k",
    "punct.semicolon_k",
    "punct.colon_k",
    "punct.question_k",
    "punct.exclamation_k",
    "punct.ellipsis_k",
    "punct.dash_k",
    "punct.quote_coverage",
    "func.negation_k",
    "func.contrast_k",
    "func.causal_k",
    "func.conditional_k",
    "func.hedge_k",
    "func.degree_k",
    "func.modal_k",
    "func.pronoun_k",
    "dialogue.ratio",
)
FEATURE_DIM = len(FEATURE_ORDER)

_VALIDATION_TEXT = (
    "这是用于校验特征顺序的中文样本文本，包含逗号、句号与分号；它是第一句话。"
    "\n\n这是第二段，也是第二句话，用来确保句长标准差可以被正常计算出来。"
)

__all__ = [
    "FEATURE_DIM",
    "FEATURE_ORDER",
    "FEATURE_VERSION",
    "feature_vector",
    "validate_feature_order",
    "vectorize",
    "vectorize_many",
]


def feature_vector(metrics: Mapping[str, float]) -> np.ndarray:
    """按 FEATURE_ORDER 把指标字典转成 27 维 float64 向量，缺失键补 0。"""
    return np.asarray([float(metrics.get(key, 0.0)) for key in FEATURE_ORDER], dtype=np.float64)


def vectorize(text: str, analyzer: StyleAnalyzer | None = None) -> np.ndarray:
    """把单段文本转成 27 维特征向量。"""
    active = analyzer or StyleAnalyzer()
    return feature_vector(active.analyze(text))


def vectorize_many(texts: Sequence[str], analyzer: StyleAnalyzer | None = None) -> np.ndarray:
    """把多段文本转成形状为 (N, 27) 的特征矩阵；空输入返回 (0, 27)。"""
    if not texts:
        return np.empty((0, FEATURE_DIM), dtype=np.float64)
    active = analyzer or StyleAnalyzer()
    return np.vstack([vectorize(text, active) for text in texts])


def validate_feature_order(analyzer: StyleAnalyzer | None = None) -> None:
    """校验 FEATURE_ORDER 与 StyleAnalyzer 实际产出键集合一致，否则抛 ValueError。"""
    active = analyzer or StyleAnalyzer()
    metrics = active.analyze(_VALIDATION_TEXT)
    missing = set(FEATURE_ORDER) - set(metrics)
    extra = set(metrics) - set(FEATURE_ORDER)
    if missing or extra:
        raise ValueError(
            f"FEATURE_ORDER 与 StyleAnalyzer 口径不一致：缺失={sorted(missing)}，多余={sorted(extra)}"
        )
    if len(FEATURE_ORDER) != FEATURE_DIM:
        raise ValueError(f"FEATURE_DIM 与 FEATURE_ORDER 长度不一致：{FEATURE_DIM}")
