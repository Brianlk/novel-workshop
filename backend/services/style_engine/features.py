"""中文文风特征的单遍提取与加权相似度。

口径说明：
- 全部指标在本地一次性遍历计算，可解释、可序列化；
- "rate" 类指标统一按每千有效字符计数（valid = 非空白字符）；
- 相似度使用尺度无关的相对差，避免句长均值等量纲差异淹没标点类指标。
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass

FEATURE_VERSION = 1

_SHORT_SENTENCE_MAX = 12
_LONG_SENTENCE_MIN = 30

_SENTENCE_SPLIT = re.compile(r"[。！？!?；;]+")
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_ELLIPSIS = "…⋯"
_DASH = "—–―"


@dataclass(frozen=True)
class _WordGroup:
    name: str
    pattern: re.Pattern[str]


def _compile_words(words: tuple[str, ...]) -> re.Pattern[str]:
    ordered = sorted(set(words), key=lambda w: (-len(w), w))
    return re.compile("|".join(re.escape(w) for w in ordered))


_FUNCTION_WORD_GROUPS = (
    _WordGroup("negation", _compile_words(("没有", "不是", "不能", "不会", "不要", "并非", "未曾", "不", "没", "无", "未", "勿", "别", "莫", "非"))),
    _WordGroup("contrast", _compile_words(("但是", "然而", "可是", "不过", "反而", "尽管", "虽然", "却", "但", "只是"))),
    _WordGroup("causal", _compile_words(("因为", "因此", "所以", "因而", "由于", "故而", "从而", "于是"))),
    _WordGroup("conditional", _compile_words(("如果", "要是", "只要", "除非", "假如", "倘若", "一旦", "若是"))),
    _WordGroup("hedge", _compile_words(("似乎", "仿佛", "好像", "大概", "或许", "也许", "可能", "约莫", "隐约", "隐隐"))),
    _WordGroup("degree", _compile_words(("非常", "极其", "十分", "相当", "格外", "尤其", "很", "太", "极", "更", "最", "颇", "稍", "略"))),
    _WordGroup("modal", _compile_words(("罢了", "吗", "呢", "吧", "啊", "呀", "嘛", "哦", "啦", "呗"))),
    _WordGroup("pronoun", _compile_words(("我们", "咱们", "你们", "他们", "她们", "它们", "自己", "大家", "我", "你", "他", "她", "它", "咱"))),
)

_PUNCTUATION_MARKS = {
    "punct.comma_k": "，,",
    "punct.period_k": "。．.",
    "punct.semicolon_k": "；;",
    "punct.colon_k": "：:",
    "punct.question_k": "？?",
    "punct.exclamation_k": "！!",
}

_QUOTE_PAIRS = (("“", "”"), ("「", "」"), ("『", "』"))

# 相似度分组权重：节奏与标点为主，功能词与对白为辅。
_GROUP_WEIGHTS = {
    "rhythm": 0.35,
    "punct": 0.25,
    "func": 0.25,
    "dialogue": 0.15,
}

_METRIC_GROUP = {}


def _register_groups() -> None:
    rhythm = (
        "rhythm.sentence_len_mean", "rhythm.sentence_len_std", "rhythm.sentence_len_cv",
        "rhythm.short_ratio", "rhythm.long_ratio",
        "rhythm.para_len_mean", "rhythm.para_len_cv",
        "rhythm.single_sentence_para_ratio", "rhythm.sentences_per_para",
    )
    punct = tuple(_PUNCTUATION_MARKS) + (
        "punct.ellipsis_k", "punct.dash_k", "punct.quote_coverage",
    )
    func = tuple(f"func.{group.name}_k" for group in _FUNCTION_WORD_GROUPS)
    for name in rhythm:
        _METRIC_GROUP[name] = "rhythm"
    for name in punct:
        _METRIC_GROUP[name] = "punct"
    for name in func:
        _METRIC_GROUP[name] = "func"
    _METRIC_GROUP["dialogue.ratio"] = "dialogue"


_register_groups()


class StyleAnalyzer:
    """一次遍历产出全部文风指标。"""

    def analyze(self, text: str) -> dict[str, float]:
        if not text or not text.strip():
            return {}
        paragraphs = [p for p in _PARAGRAPH_SPLIT.split(text) if p.strip()]
        sentences_per_para = []
        sentence_lengths: list[int] = []
        for paragraph in paragraphs:
            sentences = [s for s in _SENTENCE_SPLIT.split(paragraph) if s.strip()]
            sentences_per_para.append(len(sentences))
            sentence_lengths.extend(self._sentence_len(s) for s in sentences)

        valid_chars = sum(1 for ch in text if not ch.isspace())
        kchar = valid_chars / 1000.0

        metrics: dict[str, float] = {}
        metrics.update(self._rhythm_metrics(paragraphs, sentences_per_para, sentence_lengths))
        metrics.update(self._punctuation_metrics(text, kchar))
        metrics.update(self._function_metrics(text, kchar))
        metrics["dialogue.ratio"] = round(self._dialogue_ratio(text), 6)
        return metrics

    @staticmethod
    def _sentence_len(sentence: str) -> int:
        return sum(1 for ch in sentence if not ch.isspace())

    @staticmethod
    def _rhythm_metrics(
        paragraphs: list[str], sentences_per_para: list[int], sentence_lengths: list[int]
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}
        if sentence_lengths:
            mean = statistics.fmean(sentence_lengths)
            std = statistics.pstdev(sentence_lengths) if len(sentence_lengths) > 1 else 0.0
            metrics["rhythm.sentence_len_mean"] = round(mean, 4)
            metrics["rhythm.sentence_len_std"] = round(std, 4)
            metrics["rhythm.sentence_len_cv"] = round(std / mean, 4) if mean else 0.0
            metrics["rhythm.short_ratio"] = round(
                sum(1 for n in sentence_lengths if n <= _SHORT_SENTENCE_MAX) / len(sentence_lengths), 4
            )
            metrics["rhythm.long_ratio"] = round(
                sum(1 for n in sentence_lengths if n >= _LONG_SENTENCE_MIN) / len(sentence_lengths), 4
            )
        para_lengths = [sum(1 for ch in p if not ch.isspace()) for p in paragraphs]
        if para_lengths:
            p_mean = statistics.fmean(para_lengths)
            p_std = statistics.pstdev(para_lengths) if len(para_lengths) > 1 else 0.0
            metrics["rhythm.para_len_mean"] = round(p_mean, 4)
            metrics["rhythm.para_len_cv"] = round(p_std / p_mean, 4) if p_mean else 0.0
        if sentences_per_para:
            metrics["rhythm.single_sentence_para_ratio"] = round(
                sum(1 for n in sentences_per_para if n <= 1) / len(sentences_per_para), 4
            )
            metrics["rhythm.sentences_per_para"] = round(statistics.fmean(sentences_per_para), 4)
        return metrics

    @staticmethod
    def _punctuation_metrics(text: str, kchar: float) -> dict[str, float]:
        metrics: dict[str, float] = {}
        if kchar > 0:
            for key, marks in _PUNCTUATION_MARKS.items():
                count = sum(text.count(mark) for mark in marks)
                metrics[key] = round(count / kchar, 4)
            metrics["punct.ellipsis_k"] = round((text.count("…") + text.count("⋯")) / kchar, 4)
            metrics["punct.dash_k"] = round(sum(text.count(m) for m in _DASH) / kchar, 4)
        metrics["punct.quote_coverage"] = round(StyleAnalyzer._dialogue_ratio(text), 6)
        return metrics

    @staticmethod
    def _function_metrics(text: str, kchar: float) -> dict[str, float]:
        metrics: dict[str, float] = {}
        if kchar <= 0:
            return metrics
        for group in _FUNCTION_WORD_GROUPS:
            count = len(group.pattern.findall(text))
            metrics[f"func.{group.name}_k"] = round(count / kchar, 4)
        return metrics

    @staticmethod
    def _dialogue_ratio(text: str) -> float:
        total = sum(1 for ch in text if not ch.isspace())
        if total == 0:
            return 0.0
        quoted = 0
        for opening, closing in _QUOTE_PAIRS:
            start = 0
            while True:
                begin = text.find(opening, start)
                if begin < 0:
                    break
                end = text.find(closing, begin + 1)
                if end < 0:
                    start = begin + 1
                    continue
                quoted += sum(1 for ch in text[begin : end + 1] if not ch.isspace())
                start = end + 1
        return min(1.0, quoted / total)


class StyleComparator:
    """尺度无关的加权相似度（0~1，1 为完全一致）。"""

    def similarity(self, a: dict[str, float], b: dict[str, float]) -> float:
        common = sorted(set(a) & set(b))
        if not common:
            return 0.0
        group_diffs: dict[str, list[float]] = {}
        for key in common:
            va, vb = abs(a[key]), abs(b[key])
            diff = abs(va - vb) / (va + vb) if (va + vb) > 0 else 0.0
            group_diffs.setdefault(_METRIC_GROUP.get(key, "rhythm"), []).append(diff)
        total, weight_sum = 0.0, 0.0
        for group, diffs in group_diffs.items():
            weight = _GROUP_WEIGHTS.get(group, 0.0)
            if weight <= 0:
                continue
            total += weight * (1.0 - statistics.fmean(diffs))
            weight_sum += weight
        return round(total / weight_sum, 6) if weight_sum else 0.0
