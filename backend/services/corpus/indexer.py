"""语料索引：为切片计算特征、签名与可选向量，写入持久层。"""
from __future__ import annotations

import json
from typing import Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db.entities import (
    AuthorProfile,
    Corpus,
    CorpusChunk,
    EmbeddingVector,
    StyleFeature,
    StyleSignature,
)
from backend.services.style_engine.features import FEATURE_VERSION, StyleAnalyzer
from backend.services.style_engine.profile import AuthorProfileBuilder, ProfileInput
from backend.services.style_engine.signature import SIGNATURE_VERSION, ContentSignature
from backend.services.style_engine.window import WindowAggregator, WindowInput
from backend.settings import Settings, get_settings

ProgressCallback = Callable[[int, int], None]


class CorpusIndexer:
    def __init__(
        self,
        session: Session,
        settings: Settings | None = None,
        analyzer: StyleAnalyzer | None = None,
        signer: ContentSignature | None = None,
        embedding_backend=None,
    ):
        self.session = session
        self.settings = settings or get_settings()
        self.analyzer = analyzer or StyleAnalyzer()
        self.signer = signer or ContentSignature()
        self.embedding_backend = embedding_backend

    def index(self, corpus_id: int, progress: ProgressCallback | None = None) -> int:
        """重建全部切片的特征/签名/向量与作者画像；返回切片数。"""
        corpus = self.session.get(Corpus, corpus_id)
        if corpus is None:
            raise ValueError("语料库不存在。")
        chunks = list(
            self.session.scalars(
                select(CorpusChunk).where(CorpusChunk.corpus_id == corpus_id).order_by(CorpusChunk.source_order)
            )
        )
        if not chunks:
            corpus.index_status = "empty"
            return 0

        self._clear_existing(chunks)

        windows = WindowAggregator().build(
            [
                WindowInput(
                    article_key=chunk.article_key,
                    source_order=chunk.source_order,
                    char_count=chunk.char_count,
                    metrics=self.analyzer.analyze(chunk.content),
                )
                for chunk in chunks
            ]
        )

        profile_samples: list[ProfileInput] = []
        for position, chunk in enumerate(chunks):
            signature = self.signer.build(chunk.content)
            self.session.add(
                StyleSignature(
                    chunk_id=chunk.id,
                    signature_version=SIGNATURE_VERSION,
                    fingerprint=signature.fingerprint,
                    sketch_json=json.dumps(list(signature.sketch)),
                )
            )
            window = windows.get(chunk.source_order)
            if window is not None:
                self.session.add(
                    StyleFeature(
                        chunk_id=chunk.id,
                        feature_version=FEATURE_VERSION,
                        metrics_json=json.dumps(window.metrics, ensure_ascii=False),
                        window_start_order=window.start_order,
                        window_end_order=window.end_order,
                        window_valid_chars=window.valid_chars,
                        confidence=window.confidence,
                    )
                )
                profile_samples.append(
                    ProfileInput(
                        scene=chunk.scene,
                        char_count=chunk.char_count,
                        metrics=window.metrics,
                        confidence=window.confidence,
                    )
                )
            if progress:
                progress(position + 1, len(chunks))

        self._index_embeddings(chunks)

        # indexed = 特征/签名齐全（语义向量为可选增强，缺失不影响检索）
        corpus.index_status = "indexed"
        self._refresh_author_profile(corpus, profile_samples)
        self.session.flush()
        return len(chunks)

    def _clear_existing(self, chunks: list[CorpusChunk]) -> None:
        chunk_ids = [chunk.id for chunk in chunks]
        if not chunk_ids:
            return
        for entity in (StyleFeature, StyleSignature, EmbeddingVector):
            for row in self.session.scalars(
                select(entity).where(entity.chunk_id.in_(chunk_ids))  # type: ignore[union-attr]
            ):
                self.session.delete(row)
        self.session.flush()

    def _index_embeddings(self, chunks: list[CorpusChunk]) -> None:
        if self.embedding_backend is None:
            return
        try:
            vectors = self.embedding_backend.encode([chunk.content for chunk in chunks])
        except Exception:
            vectors = None
        if not vectors:
            return
        signature = self.embedding_backend.signature
        for chunk, vector in zip(chunks, vectors):
            if not vector:
                continue
            self.session.add(
                EmbeddingVector(
                    chunk_id=chunk.id,
                    backend=signature.backend,
                    model_id=signature.model_id,
                    model_version=signature.model_version,
                    dim=signature.dim,
                    vector=_pack_vector(vector),
                )
            )

    def _refresh_author_profile(self, corpus: Corpus, samples: list[ProfileInput]) -> None:
        profile = AuthorProfileBuilder().build(samples, FEATURE_VERSION)
        existing = self.session.scalar(
            select(AuthorProfile).where(AuthorProfile.corpus_id == corpus.id)
        )
        if existing is None:
            existing = AuthorProfile(corpus_id=corpus.id)
            self.session.add(existing)
        existing.feature_version = FEATURE_VERSION
        existing.profile_json = json.dumps(profile, ensure_ascii=False)
        existing.sample_count = profile.get("sample_count", 0)
        existing.valid_chars = profile.get("valid_chars", 0)
        existing.confidence = profile.get("confidence", 0.0)


def _pack_vector(vector: list[float]) -> bytes:
    import struct

    return struct.pack(f"<{len(vector)}f", *vector)
