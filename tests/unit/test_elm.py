"""ELM 与 27 维特征向量化单元测试。"""
from __future__ import annotations

import numpy as np
import pytest

from backend.ml.artifacts import ArtifactStore
from backend.ml.elm import ELM
from backend.ml.features_vec import (
    FEATURE_DIM,
    FEATURE_ORDER,
    feature_vector,
    validate_feature_order,
    vectorize,
    vectorize_many,
)

_SAMPLE = (
    "天空阴沉，他感到无形的压力。\n\n"
    "他快步跑向门口，声音急促而简短；外面下着大雨，情况十分紧急。"
)


def test_feature_order_is_27_dimensions():
    validate_feature_order()
    assert FEATURE_DIM == 27
    assert len(FEATURE_ORDER) == 27
    assert len(set(FEATURE_ORDER)) == 27


def test_vectorize_returns_27_dim_vector():
    vector = vectorize(_SAMPLE)
    assert isinstance(vector, np.ndarray)
    assert vector.shape == (27,)
    assert vector.dtype == np.float64


def test_feature_vector_fills_missing_keys_with_zero():
    vector = feature_vector({"rhythm.sentence_len_mean": 3.5})
    assert vector.shape == (FEATURE_DIM,)
    assert vector[FEATURE_ORDER.index("rhythm.sentence_len_mean")] == 3.5
    assert vector.sum() == 3.5


def test_vectorize_many_shape_and_empty_input():
    matrix = vectorize_many([_SAMPLE, "短句。"])
    assert matrix.shape == (2, 27)
    assert vectorize_many([]).shape == (0, 27)


def test_elm_init_rejects_invalid_hidden():
    with pytest.raises(ValueError):
        ELM(n_hidden=0)


def test_elm_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        ELM(n_hidden=4).predict(np.zeros((1, FEATURE_DIM)))


def test_elm_fit_predict_proba():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 5, size=(20, FEATURE_DIM))
    y = np.array([0, 1] * 10)
    model = ELM(n_hidden=8, seed=1).fit(X, y)

    assert model.W.shape == (FEATURE_DIM, 8)
    assert model.b.shape == (1, 8)
    assert model.beta.shape == (8, 2)

    pred = model.predict(X)
    assert pred.shape == (20,)
    assert set(pred.tolist()) <= {0, 1}

    proba = model.predict_proba(X)
    assert proba.shape == (20, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.all(proba >= 0)


def test_elm_fit_accepts_one_hot_and_rejects_bad_dimension():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 3, size=(8, FEATURE_DIM))
    one_hot = np.array([[1, 0], [0, 1]] * 4)
    model = ELM(n_hidden=6, seed=3).fit(X, one_hot)
    assert model.predict(X[:2]).shape == (2,)
    with pytest.raises(ValueError):
        model.predict(np.zeros((1, FEATURE_DIM - 1)))


def test_elm_save_load_consistency(tmp_path):
    rng = np.random.default_rng(4)
    X = rng.uniform(0, 4, size=(12, FEATURE_DIM))
    y = np.array([0, 1] * 6)
    model = ELM(n_hidden=8, seed=5).fit(X, y)
    path = ArtifactStore(tmp_path).save_model(model, {"accuracy": 1.0})[0]

    loaded = ELM.load(path)
    np.testing.assert_array_equal(loaded.W, model.W)
    np.testing.assert_array_equal(loaded.b, model.b)
    np.testing.assert_array_equal(loaded.beta, model.beta)
    np.testing.assert_array_equal(loaded.classes_, model.classes_)
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))
    np.testing.assert_allclose(loaded.predict_proba(X), model.predict_proba(X))
