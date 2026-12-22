"""多作者语料切片、标签编码与 8:2 分层划分。"""
from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from backend.ml.features_vec import vectorize_many
from backend.services.corpus.chunker import TextChunker


@dataclass(frozen=True)
class LabeledSample:
    """一条带作者/类别标签的文本样本。"""

    text: str
    label: str


class LabelEncoder:
    """字符串标签与整数索引的双向映射。"""

    def __init__(self) -> None:
        self.classes_: list[str] = []

    def fit(self, labels: Sequence[str]) -> LabelEncoder:
        self.classes_ = sorted(set(labels))
        return self

    def transform(self, labels: Sequence[str]) -> np.ndarray:
        lookup = {name: index for index, name in enumerate(self.classes_)}
        return np.asarray([lookup[label] for label in labels], dtype=np.int64)

    def fit_transform(self, labels: Sequence[str]) -> np.ndarray:
        return self.fit(labels).transform(labels)

    def inverse_transform(self, indices: Sequence[int]) -> list[str]:
        return [self.classes_[int(index)] for index in indices]


def slice_author_corpus(
    author_texts: Mapping[str, str], target_chars: int = 800, min_chars: int = 200
) -> list[LabeledSample]:
    """按作者分组切片语料，每片作为一个带标签样本。"""
    chunker = TextChunker(target_chars=target_chars, min_chars=min_chars)
    samples: list[LabeledSample] = []
    for author in sorted(author_texts):
        for draft in chunker.chunk(author_texts[author]):
            samples.append(LabeledSample(text=draft.content, label=author))
    return samples


def stratified_split(
    samples: Sequence[LabeledSample], train_ratio: float = 0.8, seed: int = 42
) -> tuple[list[LabeledSample], list[LabeledSample]]:
    """按标签分层做 8:2 划分，返回 (训练集, 测试集)。"""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio 必须位于 (0, 1) 区间")
    rng = random.Random(seed)
    by_label: dict[str, list[LabeledSample]] = defaultdict(list)
    for sample in samples:
        by_label[sample.label].append(sample)

    train: list[LabeledSample] = []
    test: list[LabeledSample] = []
    for label in sorted(by_label):
        items = by_label[label][:]
        rng.shuffle(items)
        if len(items) == 1:
            n_train = 1
        else:
            n_train = min(max(1, round(len(items) * train_ratio)), len(items) - 1)
        train.extend(items[:n_train])
        test.extend(items[n_train:])
    return train, test


def vectorize_samples(
    samples: Sequence[LabeledSample],
    encoder: LabelEncoder | None = None,
    analyzer: object | None = None,
) -> tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """把样本转成 (X, y, encoder)；encoder 为空时按样本标签自动拟合。"""
    active_encoder = encoder or LabelEncoder().fit([sample.label for sample in samples])
    labels = [sample.label for sample in samples]
    X = vectorize_many([sample.text for sample in samples], analyzer=analyzer)
    y = active_encoder.transform(labels)
    return X, y, active_encoder
