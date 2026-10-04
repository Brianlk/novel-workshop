"""切片窗口聚合：跨切片统计、不跨文章边界。"""
from __future__ import annotations

from backend.services.style_engine.window import WindowAggregator, WindowInput


def _chunk(key: str, order: int, chars: int, ratio: float) -> WindowInput:
    return WindowInput(
        article_key=key,
        source_order=order,
        char_count=chars,
        metrics={"dialogue.ratio": ratio, "punct.period_k": 10.0},
    )


def test_window_merges_neighbors_within_article():
    aggregator = WindowAggregator(target_chars=1000)
    chunks = [
        _chunk("A", 0, 400, 0.1),
        _chunk("A", 1, 400, 0.3),
        _chunk("A", 2, 400, 0.5),
    ]
    results = aggregator.build(chunks)
    middle = results[1]
    assert middle.start_order == 0
    assert middle.end_order == 2
    assert middle.valid_chars == 1200
    # 加权平均：400*0.1 + 400*0.3 + 400*0.5 / 1200 = 0.3
    assert abs(middle.metrics["dialogue.ratio"] - 0.3) < 1e-6


def test_window_never_crosses_article_boundary():
    aggregator = WindowAggregator(target_chars=5000)
    chunks = [
        _chunk("A", 0, 300, 0.1),
        _chunk("B", 1, 300, 0.9),
    ]
    results = aggregator.build(chunks)
    first, second = results[0], results[1]
    assert first.start_order == 0 and first.end_order == 0
    assert second.start_order == 1 and second.end_order == 1
    # 孤立切片的置信度反映其样本量
    assert first.confidence == round(min(1.0, 300 / 1600), 4)


def test_confidence_saturates_with_window_chars():
    aggregator = WindowAggregator(target_chars=3000)
    chunks = [_chunk("A", i, 800, 0.2) for i in range(4)]
    results = aggregator.build(chunks)
    assert all(r.confidence == 1.0 for r in results.values())
