"""文风特征提取与加权相似度。"""
from __future__ import annotations

from backend.services.style_engine.features import StyleAnalyzer, StyleComparator


def _repeat(text: str, times: int) -> str:
    return (text + "\n\n") * times


NARRATION_SLOW = _repeat(
    "暮色顺着山脊漫下来的时候，远处海面上最后一点光也熄灭了，只剩下灯塔每隔十几秒钟转过去的一道白影，"
    "在浓得化不开的雾里显得格外单薄而遥远。",
    8,
)

NARRATION_SLOW_VARIANT = _repeat(
    "夜色沿着海岸线铺开的时候，天边残存的微光终于沉了下去，只剩灯塔每过十几秒扫过来的一道白光，"
    "在化不开的浓雾里显得格外稀薄而模糊。",
    8,
)

DIALOGUE_FAST = _repeat(
    "“你看见信了吗？”他问。\n\n“没有。”她摇头。\n\n“再找找！”他说。\n\n“哦。”她应了一声。",
    30,
)


def test_dialogue_ratio_detected():
    metrics = StyleAnalyzer().analyze(DIALOGUE_FAST)
    assert metrics["dialogue.ratio"] > 0.3
    assert StyleAnalyzer().analyze(NARRATION_SLOW)["dialogue.ratio"] < 0.05


def test_sentence_rhythm_metrics():
    fast = StyleAnalyzer().analyze(DIALOGUE_FAST)
    slow = StyleAnalyzer().analyze(NARRATION_SLOW)
    assert fast["rhythm.sentence_len_mean"] < slow["rhythm.sentence_len_mean"]
    assert fast["rhythm.short_ratio"] > slow["rhythm.short_ratio"]


def test_punctuation_per_kchar():
    text = "一句话。" + "又是一句话。" * 50  # 51 个句号
    metrics = StyleAnalyzer().analyze(text)
    valid = sum(1 for ch in text if not ch.isspace())
    expected = 51 / (valid / 1000)
    assert abs(metrics["punct.period_k"] - round(expected, 4)) < 0.5


def test_empty_text_returns_no_metrics():
    assert StyleAnalyzer().analyze("") == {}
    assert StyleAnalyzer().analyze("   \n  ") == {}


def test_similarity_same_style_beats_cross_style():
    analyzer = StyleAnalyzer()
    comparator = StyleComparator()
    base = analyzer.analyze(NARRATION_SLOW)
    variant = analyzer.analyze(NARRATION_SLOW_VARIANT)
    cross = analyzer.analyze(DIALOGUE_FAST)

    same = comparator.similarity(base, variant)
    diff = comparator.similarity(base, cross)
    assert same > 0.6
    assert same > diff
    assert diff < 0.6


def test_similarity_identical_and_disjoint():
    comparator = StyleComparator()
    analyzer = StyleAnalyzer()
    metrics = analyzer.analyze(NARRATION_SLOW)
    assert comparator.similarity(metrics, dict(metrics)) == 1.0
    assert comparator.similarity(metrics, {}) == 0.0
