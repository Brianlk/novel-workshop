"""语料索引器：特征/签名写入、状态流转与画像刷新。"""
from __future__ import annotations

import json

from sqlalchemy import select

from backend.db.entities import Corpus, CorpusChunk, StyleFeature, StyleSignature
from backend.services.corpus.indexer import CorpusIndexer


def _build_corpus(session, texts: list[str]) -> int:
    corpus = Corpus(name="测试语料")
    session.add(corpus)
    session.flush()
    for order, text in enumerate(texts):
        session.add(
            CorpusChunk(
                corpus_id=corpus.id,
                article_key="article-1",
                source_order=order,
                content=text,
                content_hash=f"hash-{order}",
                char_count=len(text),
                scene="narration",
            )
        )
    session.flush()
    return corpus.id


TEXT = (
    "暮色顺着山脊漫下来的时候，远处海面上最后一点光也熄灭了，只剩下灯塔每隔十几秒钟转过去的一道白影，"
    "在浓得化不开的雾里显得格外单薄而遥远。" * 3
)


def test_index_writes_features_and_signatures(session):
    corpus_id = _build_corpus(session, [TEXT, TEXT, TEXT])
    progress_log = []
    count = CorpusIndexer(session).index(corpus_id, progress=lambda done, total: progress_log.append((done, total)))

    assert count == 3
    assert progress_log[-1] == (3, 3)

    corpus = session.get(Corpus, corpus_id)
    # 向量为可选增强：特征/签名齐全即视为可检索
    assert corpus.index_status == "indexed"

    features = session.scalars(select(StyleFeature)).all()
    signatures = session.scalars(select(StyleSignature)).all()
    assert len(features) == 3
    assert len(signatures) == 3
    assert "dialogue.ratio" in json.loads(features[0].metrics_json)


def test_index_is_rebuildable(session):
    corpus_id = _build_corpus(session, [TEXT, TEXT])
    indexer = CorpusIndexer(session)
    indexer.index(corpus_id)
    indexer.index(corpus_id)

    assert len(session.scalars(select(StyleFeature)).all()) == 2
    assert len(session.scalars(select(StyleSignature)).all()) == 2


def test_index_empty_corpus(session):
    corpus = Corpus(name="空语料")
    session.add(corpus)
    session.flush()
    assert CorpusIndexer(session).index(corpus.id) == 0
    assert corpus.index_status == "empty"


def test_index_missing_corpus_raises(session):
    import pytest

    with pytest.raises(ValueError):
        CorpusIndexer(session).index(999)
