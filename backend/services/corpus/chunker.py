"""语料切片与规则场景标注。"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from backend.services.style_engine.features import StyleAnalyzer

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT = re.compile(r"[。！？!?；;]+")

MAX_CHUNKS = 5000


@dataclass
class ChunkDraft:
    content: str
    source_order: int
    char_count: int
    content_hash: str
    scene: str
    pace: str
    dialogue_ratio: float


class TextChunker:
    def __init__(
        self,
        analyzer: StyleAnalyzer | None = None,
        target_chars: int = 800,
        min_chars: int = 200,
        max_chunks: int = MAX_CHUNKS,
    ):
        self.analyzer = analyzer or StyleAnalyzer()
        self.target_chars = target_chars
        self.min_chars = min_chars
        self.max_chunks = max_chunks

    def chunk(self, text: str) -> list[ChunkDraft]:
        paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT.split(text) if p.strip()]
        if not paragraphs:
            return []
        groups = self._group_paragraphs(paragraphs)
        drafts: list[ChunkDraft] = []
        for group in groups[: self.max_chunks]:
            content = "\n\n".join(group)
            metrics = self.analyzer.analyze(content)
            drafts.append(
                ChunkDraft(
                    content=content,
                    source_order=len(drafts),
                    char_count=len(content),
                    content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                    scene=self._scene(metrics),
                    pace=self._pace(metrics),
                    dialogue_ratio=metrics.get("dialogue.ratio", 0.0),
                )
            )
        return drafts

    def _group_paragraphs(self, paragraphs: list[str]) -> list[list[str]]:
        groups: list[list[str]] = []
        current: list[str] = []
        current_chars = 0

        def flush() -> None:
            nonlocal current, current_chars
            if current:
                if groups and current_chars < self.min_chars:
                    groups[-1].extend(current)
                else:
                    groups.append(current)
            current, current_chars = [], 0

        for paragraph in paragraphs:
            pieces = (
                [paragraph]
                if len(paragraph) <= self.target_chars * 2
                else self._split_long_paragraph(paragraph)
            )
            for piece in pieces:
                current.append(piece)
                current_chars += len(piece)
                if current_chars >= self.target_chars:
                    flush()
        flush()
        return [g for g in groups if g]

    def _split_long_paragraph(self, paragraph: str) -> list[str]:
        pieces = []
        buffer: list[str] = []
        buffer_chars = 0
        for sentence in _SENTENCE_SPLIT.split(paragraph):
            if not sentence.strip():
                continue
            buffer.append(sentence)
            buffer_chars += len(sentence)
            if buffer_chars >= self.target_chars:
                pieces.append("".join(buffer))
                buffer, buffer_chars = [], 0
        if buffer:
            pieces.append("".join(buffer))
        return pieces

    @staticmethod
    def _scene(metrics: dict[str, float]) -> str:
        dialogue = metrics.get("dialogue.ratio", 0.0)
        if dialogue >= 0.35:
            return "dialogue"
        hedge = metrics.get("func.hedge_k", 0.0)
        if hedge >= 6.0:
            return "psychology"
        mean_len = metrics.get("rhythm.sentence_len_mean", 20.0)
        punct = metrics.get("punct.comma_k", 0.0) + metrics.get("punct.period_k", 0.0)
        if mean_len >= 26 and punct < 18:
            return "environment"
        if mean_len <= 14:
            return "action"
        return "narration"

    @staticmethod
    def _pace(metrics: dict[str, float]) -> str:
        mean_len = metrics.get("rhythm.sentence_len_mean", 20.0)
        if mean_len <= 16:
            return "fast"
        if mean_len >= 24:
            return "slow"
        return "medium"
