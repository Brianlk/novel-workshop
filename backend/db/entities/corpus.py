"""文风语料域实体：语料库、切片、特征、签名、向量与作者画像。

与范例模板的 Style Card 相互独立：语料库面向大规模导入与检索。
"""
from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import Base, TimestampMixin

# 语料索引状态：empty -> imported(有切片无向量) -> indexed(向量可选，特征齐全)
CORPUS_STATUSES = ("empty", "imported", "indexed")

SCENE_TYPES = ("dialogue", "action", "psychology", "environment", "transition", "narration", "mixed")
PACE_TYPES = ("fast", "medium", "slow")


class Corpus(TimestampMixin, Base):
    """一个文风语料库（通常对应一位作者的一批作品）。"""

    __tablename__ = "corpora"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    total_chars: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    index_status: Mapped[str] = mapped_column(String(30), default="empty", nullable=False)

    chunks: Mapped[list[CorpusChunk]] = relationship(
        back_populates="corpus", cascade="all, delete-orphan", order_by="CorpusChunk.source_order"
    )
    author_profile: Mapped[AuthorProfile | None] = relationship(
        back_populates="corpus", cascade="all, delete-orphan", uselist=False
    )


class CorpusChunk(TimestampMixin, Base):
    """语料切片；风格特征、签名与向量各自独立成表。"""

    __tablename__ = "corpus_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    corpus_id: Mapped[int] = mapped_column(
        ForeignKey("corpora.id", ondelete="CASCADE"), nullable=False, index=True
    )
    article_key: Mapped[str] = mapped_column(String(64), default="", nullable=False, index=True)
    source_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    content: Mapped[str] = mapped_column(Text, default="", nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), default="", nullable=False, index=True)
    char_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    scene: Mapped[str] = mapped_column(String(50), default="mixed", nullable=False, index=True)
    pace: Mapped[str] = mapped_column(String(30), default="medium", nullable=False)
    dialogue_ratio: Mapped[float] = mapped_column(default=0.0, nullable=False)
    is_enabled: Mapped[bool] = mapped_column(default=True, nullable=False)

    corpus: Mapped[Corpus] = relationship(back_populates="chunks")
    feature: Mapped[StyleFeature | None] = relationship(
        back_populates="chunk", cascade="all, delete-orphan", uselist=False
    )
    signature: Mapped[StyleSignature | None] = relationship(
        back_populates="chunk", cascade="all, delete-orphan", uselist=False
    )
    embedding: Mapped[EmbeddingVector | None] = relationship(
        back_populates="chunk", cascade="all, delete-orphan", uselist=False
    )


class StyleFeature(Base):
    """切片的本地文风特征（单遍提取，JSON 存储，带版本）。"""

    __tablename__ = "style_features"
    __table_args__ = (UniqueConstraint("chunk_id", name="uq_style_feature_chunk"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chunk_id: Mapped[int] = mapped_column(
        ForeignKey("corpus_chunks.id", ondelete="CASCADE"), nullable=False
    )
    feature_version: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    # 窗口聚合信息：参与聚合的相邻切片范围与有效字数
    window_start_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    window_end_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    window_valid_chars: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    confidence: Mapped[float] = mapped_column(default=0.0, nullable=False)

    chunk: Mapped[CorpusChunk] = relationship(back_populates="feature")


class StyleSignature(Base):
    """切片的内容指纹：Simhash 指纹 + 稀疏 sketch，用于复用惩罚。"""

    __tablename__ = "style_signatures"
    __table_args__ = (UniqueConstraint("chunk_id", name="uq_style_signature_chunk"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chunk_id: Mapped[int] = mapped_column(
        ForeignKey("corpus_chunks.id", ondelete="CASCADE"), nullable=False
    )
    signature_version: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    fingerprint: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    # 最小哈希 sketch（JSON 数组），用于与写作上下文的精确重合度计算
    sketch_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)

    chunk: Mapped[CorpusChunk] = relationship(back_populates="signature")


class EmbeddingVector(Base):
    """切片语义向量；记录后端签名，签名不一致禁止混用。"""

    __tablename__ = "embedding_vectors"
    __table_args__ = (UniqueConstraint("chunk_id", name="uq_embedding_vector_chunk"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chunk_id: Mapped[int] = mapped_column(
        ForeignKey("corpus_chunks.id", ondelete="CASCADE"), nullable=False
    )
    backend: Mapped[str] = mapped_column(String(50), nullable=False, default="")
    model_id: Mapped[str] = mapped_column(String(100), nullable=False, default="")
    model_version: Mapped[str] = mapped_column(String(100), nullable=False, default="")
    dim: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    vector: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)

    chunk: Mapped[CorpusChunk] = relationship(back_populates="embedding")


class AuthorProfile(TimestampMixin, Base):
    """从语料切片聚合的本地统计画像（区别于 LLM 风格卡）。"""

    __tablename__ = "author_profiles"
    __table_args__ = (UniqueConstraint("corpus_id", name="uq_author_profile_corpus"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    corpus_id: Mapped[int] = mapped_column(
        ForeignKey("corpora.id", ondelete="CASCADE"), nullable=False
    )
    feature_version: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    profile_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    valid_chars: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    confidence: Mapped[float] = mapped_column(default=0.0, nullable=False)

    corpus: Mapped[Corpus] = relationship(back_populates="author_profile")
