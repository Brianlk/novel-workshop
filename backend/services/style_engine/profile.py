"""作者画像：语料切片特征按场景聚合的本地统计概览。"""
from __future__ import annotations

import statistics
from dataclasses import dataclass


@dataclass
class ProfileInput:
    scene: str
    char_count: int
    metrics: dict[str, float]
    confidence: float


class AuthorProfileBuilder:
    """聚合作者整体与分场景的文风画像；置信度随样本量增长。"""

    MIN_RELIABLE_SAMPLES = 8

    def build(self, samples: list[ProfileInput], feature_version: int) -> dict:
        if not samples:
            return {
                "feature_version": feature_version,
                "overall": {},
                "scenes": {},
                "sample_count": 0,
                "valid_chars": 0,
                "confidence": 0.0,
            }
        scenes: dict[str, list[ProfileInput]] = {}
        for sample in samples:
            scenes.setdefault(sample.scene, []).append(sample)

        scene_profiles = {
            scene: self._aggregate(members) for scene, members in scenes.items() if members
        }
        overall = self._aggregate(samples)
        return {
            "feature_version": feature_version,
            "overall": overall["metrics"],
            "scenes": {scene: profile["metrics"] for scene, profile in scene_profiles.items()},
            "scene_reliability": {
                scene: profile["reliability"] for scene, profile in scene_profiles.items()
            },
            "sample_count": len(samples),
            "valid_chars": sum(s.char_count for s in samples),
            "confidence": overall["reliability"],
        }

    def _aggregate(self, samples: list[ProfileInput]) -> dict:
        keys: set[str] = set()
        for sample in samples:
            keys.update(sample.metrics)
        total_chars = sum(s.char_count for s in samples) or 1
        metrics = {
            key: round(
                statistics.fmean([s.metrics.get(key, 0.0) for s in samples]), 6
            )
            for key in sorted(keys)
        }
        avg_confidence = statistics.fmean([s.confidence for s in samples])
        sample_factor = min(1.0, len(samples) / self.MIN_RELIABLE_SAMPLES)
        return {
            "metrics": metrics,
            "reliability": round(0.5 * avg_confidence * sample_factor + 0.5 * sample_factor, 4),
            "total_chars": total_chars,
        }
