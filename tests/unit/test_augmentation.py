"""数据增强函数单元测试。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.ml import augmentation
from backend.ml.augmentation import (
    augment_text,
    paraphrase_roundtrip,
    perturb_features,
    shuffle_sentences,
    synonym_replace,
)
from backend.ml.features_vec import FEATURE_DIM, vectorize


def test_numpy_imported_at_module_top():
    source = Path(augmentation.__file__).read_text(encoding="utf-8")
    import_line = "import numpy as np"
    assert import_line in source
    assert source.index(import_line) < source.index("\ndef ")


def test_synonym_replace_rate_control():
    text = "他高兴地注视着远方。"
    rng = np.random.default_rng(0)
    assert synonym_replace(text, rng=rng, rate=1.0) == "他喜悦地凝视着远方。"
    assert synonym_replace(text, rng=rng, rate=0.0) == text


def test_shuffle_sentences_preserves_sentences():
    text = "第一句。第二句！第三句？"
    rng = np.random.default_rng(1)
    output = shuffle_sentences(text, rng=rng)
    assert isinstance(output, str)
    assert sorted(output) == sorted(text)
    assert shuffle_sentences("只有一个句子。", rng=rng) == "只有一个句子。"


def test_perturb_features_shape_and_type():
    vector = vectorize("他快步跑向门口，声音急促而简短。")
    assert vector.shape == (FEATURE_DIM,)
    rng = np.random.default_rng(2)
    noisy = perturb_features(vector, rng=rng, noise_std=0.05)
    assert isinstance(noisy, np.ndarray)
    assert noisy.shape == vector.shape
    assert noisy.dtype == np.float64
    np.testing.assert_array_equal(perturb_features(vector, rng=rng, noise_std=0.0), vector)


def test_augment_text_and_paraphrase_roundtrip():
    text = "他高兴地注视着远方。天气寒冷，忽然下起雨来。"
    rng = np.random.default_rng(3)
    augmented = augment_text(text, rng=rng, synonym_rate=1.0)
    assert isinstance(augmented, str) and augmented.strip()
    assert augmented.count("。") == text.count("。")
    assert augmented.count("，") == text.count("，")

    only_synonym = augment_text(text, rng=rng, synonym_rate=1.0, shuffle=False)
    assert "喜悦" in only_synonym and "凝视" in only_synonym
    assert "严寒" in only_synonym and "骤然" in only_synonym
    assert isinstance(paraphrase_roundtrip(text, rng=rng), str)
