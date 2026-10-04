"""两阶段文风检索：本地特征粗筛 → 复用惩罚 + MMR 多样性重排。

只把最终选中的片段交给提示词；语义向量是可选加分项，缺失时自动降级。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from backend.services.style_engine.features import StyleComparator
from backend.services.style_engine.signature import ContentSignature, Signature

DEFAULT_RESULT_COUNT = 5
DEFAULT_COARSE_MULTIPLIER = 6
DEFAULT_OVERLAP_PENALTY = 0.6
DEFAULT_MMR_LAMBDA = 0.7
STYLE_WEIGHT = 0.75
EMBEDDING_WEIGHT = 0.25
SCENE_MATCH_BONUS = 0.05


@dataclass
class CandidateChunk:
    """检索输入的内存视图，由调用方从持久层组装。"""

    chunk_id: int
    content: str
    scene: str
    metrics: dict[str, float]
    sketch: tuple[int, ...] = ()
    embedding: list[float] | None = None
    is_enabled: bool = True


@dataclass
class RetrievedChunk:
    chunk_id: int
    content: str
    score: float
    style_score: float
    overlap: float
    scene: str
    reasons: list[str] = field(default_factory=list)


class StyleRetriever:
    def __init__(
        self,
        comparator: StyleComparator | None = None,
        signer: ContentSignature | None = None,
        result_count: int = DEFAULT_RESULT_COUNT,
        coarse_multiplier: int = DEFAULT_COARSE_MULTIPLIER,
        overlap_penalty: float = DEFAULT_OVERLAP_PENALTY,
        mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    ):
        self.comparator = comparator or StyleComparator()
        self.signer = signer or ContentSignature()
        self.result_count = result_count
        self.coarse_multiplier = coarse_multiplier
        self.overlap_penalty = overlap_penalty
        self.mmr_lambda = mmr_lambda

    def retrieve(
        self,
        query_text: str,
        candidates: list[CandidateChunk],
        query_scene: str = "",
        query_metrics: dict[str, float] | None = None,
        query_embedding: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        pool = [c for c in candidates if c.is_enabled]
        if not pool or not query_text.strip():
            return []

        if query_metrics is None:
            query_metrics = {}
        query_signature = self.signer.build(query_text)

        coarse = self._coarse_rank(
            pool, query_metrics, query_scene, query_embedding
        )
        if not coarse:
            return []
        return self._rerank(coarse, query_signature)

    def _coarse_rank(
        self,
        pool: list[CandidateChunk],
        query_metrics: dict[str, float],
        query_scene: str,
        query_embedding: list[float] | None,
    ) -> list[tuple[CandidateChunk, float, float]]:
        use_embedding = query_embedding is not None
        scored: list[tuple[CandidateChunk, float, float]] = []
        for chunk in pool:
            style_score = (
                self.comparator.similarity(query_metrics, chunk.metrics)
                if query_metrics
                else 0.0
            )
            embed_score = (
                self._cosine(query_embedding, chunk.embedding)
                if use_embedding and chunk.embedding
                else 0.0
            )
            score = STYLE_WEIGHT * style_score + EMBEDDING_WEIGHT * embed_score
            if query_scene and chunk.scene == query_scene:
                score += SCENE_MATCH_BONUS
            scored.append((chunk, score, style_score))
        scored.sort(key=lambda item: item[1], reverse=True)
        limit = max(self.result_count * self.coarse_multiplier, self.result_count)
        return scored[:limit]

    def _rerank(
        self, coarse: list[tuple[CandidateChunk, float, float]], query_signature: Signature
    ) -> list[RetrievedChunk]:
        entries = []
        for chunk, coarse_score, style_score in coarse:
            overlap = self.signer.overlap(
                query_signature, Signature(0, chunk.sketch)
            )
            penalized = coarse_score - self.overlap_penalty * overlap
            entries.append(
                {
                    "chunk": chunk,
                    "score": penalized,
                    "style_score": style_score,
                    "overlap": overlap,
                }
            )

        selected: list[dict] = []
        remaining = list(entries)
        while remaining and len(selected) < self.result_count:
            best = None
            for entry in remaining:
                mmr = self._mmr_score(entry, selected)
                if best is None or mmr > best[1]:
                    best = (entry, mmr)
            chosen = best[0]
            selected.append(chosen)
            remaining.remove(chosen)

        results = []
        for entry in selected:
            reasons = []
            if entry["style_score"] >= 0.6:
                reasons.append("文风特征接近")
            if entry["overlap"] >= 0.3:
                reasons.append("内容重合较高，已施加惩罚")
            if not reasons:
                reasons.append("综合排序入选")
            results.append(
                RetrievedChunk(
                    chunk_id=entry["chunk"].chunk_id,
                    content=entry["chunk"].content,
                    score=round(entry["score"], 6),
                    style_score=round(entry["style_score"], 6),
                    overlap=entry["overlap"],
                    scene=entry["chunk"].scene,
                    reasons=reasons,
                )
            )
        return results

    def _mmr_score(self, entry: dict, selected: list[dict]) -> float:
        if not selected:
            return entry["score"]
        max_similarity = max(
            self.comparator.similarity(entry["chunk"].metrics, item["chunk"].metrics)
            for item in selected
        )
        return self.mmr_lambda * entry["score"] - (1 - self.mmr_lambda) * max_similarity

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
