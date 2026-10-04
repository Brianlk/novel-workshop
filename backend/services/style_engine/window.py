"""切片邻接窗口：聚合相邻切片提高统计稳定性，不跨文章边界。"""
from __future__ import annotations

from dataclasses import dataclass

WINDOW_TARGET_CHARS = 2400
# 达到此有效字数后置信度封顶
WINDOW_CONFIDENCE_SATURATION = 1600


@dataclass
class WindowInput:
    article_key: str
    source_order: int
    char_count: int
    metrics: dict[str, float]


@dataclass
class WindowResult:
    start_order: int
    end_order: int
    valid_chars: int
    metrics: dict[str, float]
    confidence: float


class WindowAggregator:
    """对每个切片，在同一篇文章内向前后扩展到目标字数后做加权平均。"""

    def __init__(self, target_chars: int = WINDOW_TARGET_CHARS):
        self.target_chars = target_chars

    def build(self, chunks: list[WindowInput]) -> dict[int, WindowResult]:
        results: dict[int, WindowResult] = {}
        by_article: dict[str, list[WindowInput]] = {}
        for chunk in chunks:
            by_article.setdefault(chunk.article_key, []).append(chunk)
        for members in by_article.values():
            members.sort(key=lambda c: c.source_order)
            for index, chunk in enumerate(members):
                window = [chunk]
                total = chunk.char_count
                left, right = index - 1, index + 1
                while total < self.target_chars and (left >= 0 or right < len(members)):
                    if left >= 0 and (right >= len(members) or members[left].char_count >= members[right].char_count):
                        window.insert(0, members[left])
                        total += members[left].char_count
                        left -= 1
                    elif right < len(members):
                        window.append(members[right])
                        total += members[right].char_count
                        right += 1
                    else:
                        break
                results[chunk.source_order] = WindowResult(
                    start_order=window[0].source_order,
                    end_order=window[-1].source_order,
                    valid_chars=total,
                    metrics=self._weighted_mean(window),
                    confidence=round(min(1.0, total / WINDOW_CONFIDENCE_SATURATION), 4),
                )
        return results

    @staticmethod
    def _weighted_mean(window: list[WindowInput]) -> dict[str, float]:
        keys: set[str] = set()
        for item in window:
            keys.update(item.metrics)
        total_chars = sum(item.char_count for item in window) or 1
        merged: dict[str, float] = {}
        for key in keys:
            merged[key] = round(
                sum(item.metrics.get(key, 0.0) * item.char_count for item in window) / total_chars, 6
            )
        return merged
