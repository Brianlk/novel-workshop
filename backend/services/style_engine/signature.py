"""内容指纹：字符 3-gram 的 64 位 Simhash + 最小哈希 sketch。

用途是检测写作上下文与候选片段的内容重合（复用惩罚），不用于文风相似度。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SIGNATURE_VERSION = 1

_WHITESPACE = re.compile(r"\s+")
_MASK64 = (1 << 64) - 1
_SKETCH_SIZE = 64
_GRAM = 3


def _fnv1a_64(data: str) -> int:
    """FNV-1a 64 位哈希。"""
    h = 0xCBF29CE484222325
    for ch in data:
        h ^= ord(ch)
        h = (h * 0x100000001B3) & _MASK64
    return h


def _shingles(text: str) -> set[int]:
    normalized = _WHITESPACE.sub("", text)
    if len(normalized) < _GRAM:
        return {_fnv1a_64(normalized)} if normalized else set()
    return {
        _fnv1a_64(normalized[i : i + _GRAM]) for i in range(len(normalized) - _GRAM + 1)
    }


@dataclass(frozen=True)
class Signature:
    fingerprint: int
    sketch: tuple[int, ...]


class ContentSignature:
    """从文本构造内容签名并计算重合度。"""

    def build(self, text: str) -> Signature:
        hashes = _shingles(text)
        if not hashes:
            return Signature(0, ())
        sketch = tuple(sorted(hashes)[:_SKETCH_SIZE])
        return Signature(fingerprint=self._simhash(hashes), sketch=sketch)

    @staticmethod
    def _simhash(hashes: set[int]) -> int:
        bits = [0] * 64
        for h in hashes:
            for i in range(64):
                bits[i] += 1 if (h >> i) & 1 else -1
        value = 0
        for i, count in enumerate(bits):
            if count > 0:
                value |= 1 << i
        return value

    @staticmethod
    def overlap(a: Signature, b: Signature) -> float:
        """sketch 重合度：|A∩B| / min(|A|,|B|)，0~1。"""
        if not a.sketch or not b.sketch:
            return 0.0
        common = len(set(a.sketch) & set(b.sketch))
        return round(common / min(len(a.sketch), len(b.sketch)), 6)

    @staticmethod
    def fingerprint_similarity(a: Signature, b: Signature) -> float:
        """Simhash 汉明距离换算的相似度，0~1。"""
        distance = bin(a.fingerprint ^ b.fingerprint).count("1")
        return round(1.0 - distance / 64.0, 6)
