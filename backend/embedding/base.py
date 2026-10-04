"""向量后端协议与空实现。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class EmbeddingSignature:
    """后端身份签名；不一致的向量禁止混用。"""

    backend: str
    model_id: str
    model_version: str
    dim: int

    def as_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "dim": self.dim,
        }


class EmbeddingBackend(Protocol):
    @property
    def signature(self) -> EmbeddingSignature: ...

    def encode(self, texts: list[str]) -> list[list[float]] | None: ...


class NullEmbedding:
    """降级实现：无模型可用时返回 None，检索退回纯文风特征。"""

    @property
    def signature(self) -> EmbeddingSignature:
        return EmbeddingSignature(backend="null", model_id="", model_version="", dim=0)

    def encode(self, texts: list[str]) -> list[list[float]] | None:
        return None
