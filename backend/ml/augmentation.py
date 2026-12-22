"""训练数据增强：同义词替换、句子乱序、离线近似回译与特征扰动。

全部在本地完成，不调用任何网络翻译服务。
"""
from __future__ import annotations

import re

import numpy as np

_SENTENCE_SPLIT = re.compile(r"([。！？!?；;]+)")

_SYNONYMS: dict[str, str] = {
    "高兴": "喜悦",
    "美丽": "漂亮",
    "忽然": "骤然",
    "寂静": "安静",
    "寒冷": "严寒",
    "奔跑": "奔驰",
    "说话": "交谈",
    "注视": "凝视",
    "思考": "思索",
    "仿佛": "好像",
}

__all__ = [
    "augment_text",
    "paraphrase_roundtrip",
    "perturb_features",
    "shuffle_sentences",
    "synonym_replace",
]


def synonym_replace(text: str, rng: np.random.Generator | None = None, rate: float = 0.1) -> str:
    """以给定概率把文本中的词替换为同义词。"""
    generator = rng or np.random.default_rng()
    result = text
    for source, target in _SYNONYMS.items():
        if source in result and generator.random() < rate:
            result = result.replace(source, target)
    return result


def shuffle_sentences(text: str, rng: np.random.Generator | None = None) -> str:
    """按中文句末标点切分后随机重排句子，保留各句原有标点。"""
    generator = rng or np.random.default_rng()
    parts = _SENTENCE_SPLIT.split(text)
    sentences: list[str] = []
    for index in range(0, len(parts), 2):
        sentence = parts[index]
        if index + 1 < len(parts):
            sentence += parts[index + 1]
        if sentence.strip():
            sentences.append(sentence)
    if len(sentences) < 2:
        return text
    generator.shuffle(sentences)
    return "".join(sentences)


def paraphrase_roundtrip(text: str, rng: np.random.Generator | None = None) -> str:
    """离线近似“回译”：同义替换后重排句子，绝不访问外部翻译接口。"""
    generator = rng or np.random.default_rng()
    return shuffle_sentences(synonym_replace(text, rng=generator), rng=generator)


def perturb_features(
    vector: np.ndarray, rng: np.random.Generator | None = None, noise_std: float = 0.01
) -> np.ndarray:
    """对特征向量叠加高斯噪声，用于特征层扩增。"""
    generator = rng or np.random.default_rng()
    values = np.asarray(vector, dtype=np.float64)
    return values + generator.normal(0.0, noise_std, size=values.shape)


def augment_text(
    text: str,
    rng: np.random.Generator | None = None,
    synonym_rate: float = 0.1,
    shuffle: bool = True,
) -> str:
    """组合同义替换与句子乱序，生成一条增强文本。"""
    generator = rng or np.random.default_rng()
    result = synonym_replace(text, rng=generator, rate=synonym_rate)
    if shuffle:
        result = shuffle_sentences(result, rng=generator)
    return result
