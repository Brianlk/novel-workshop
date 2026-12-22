"""小说工坊本地文风分类器：纯 NumPy ELM 与 27 维特征管线。"""
from __future__ import annotations

from backend.ml.artifacts import ArtifactStore
from backend.ml.augmentation import (
    augment_text,
    paraphrase_roundtrip,
    perturb_features,
    shuffle_sentences,
    synonym_replace,
)
from backend.ml.dataset import (
    LabelEncoder,
    LabeledSample,
    slice_author_corpus,
    stratified_split,
    vectorize_samples,
)
from backend.ml.elm import ELM
from backend.ml.features_vec import (
    FEATURE_DIM,
    FEATURE_ORDER,
    FEATURE_VERSION,
    feature_vector,
    validate_feature_order,
    vectorize,
    vectorize_many,
)

__all__ = [
    "ArtifactStore",
    "ELM",
    "FEATURE_DIM",
    "FEATURE_ORDER",
    "FEATURE_VERSION",
    "LabelEncoder",
    "LabeledSample",
    "augment_text",
    "feature_vector",
    "paraphrase_roundtrip",
    "perturb_features",
    "shuffle_sentences",
    "slice_author_corpus",
    "stratified_split",
    "synonym_replace",
    "validate_feature_order",
    "vectorize",
    "vectorize_many",
    "vectorize_samples",
]
