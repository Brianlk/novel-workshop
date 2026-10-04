"""语义向量后端：仅本地实现 + 降级策略（远程后端已按产品决策删除）。"""
from backend.embedding.base import EmbeddingBackend, EmbeddingSignature, NullEmbedding

__all__ = ["EmbeddingBackend", "EmbeddingSignature", "NullEmbedding"]
