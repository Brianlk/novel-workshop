"""Token 估算与预算状态。"""
from __future__ import annotations

from backend.services.generation.budget import BudgetPlanner, estimate_tokens
from backend.settings import Settings


def test_cjk_estimate_close_to_char_count():
    text = "这是一段用于估算的中文文本，共二十个字左右。"
    tokens = estimate_tokens(text)
    assert tokens >= len(text)  # 保守系数放大后不低于字数
    assert tokens <= len(text) * 1.5


def test_ascii_estimate_quarter_of_chars():
    text = "abcdefgh" * 10  # 80 个 ASCII 字符
    tokens = estimate_tokens(text)
    assert 20 <= tokens <= 40


def test_statuses_safe_warning_over():
    planner = BudgetPlanner(Settings())
    provider, model = "openai", "gpt-4o"  # 128k 窗口

    small = planner.evaluate("draft", "短文本。", provider, model, max_tokens=4096)
    assert small.status == "safe"
    assert small.remaining_tokens > 0
    assert small.notes == []

    # 128k 窗口 - 4096 输出 - 2048 安全 = ~122k 可用；构造接近与超出
    big_text = "字" * 200_000
    over = planner.evaluate("draft", big_text, provider, model, max_tokens=4096)
    assert over.status == "over"
    assert over.notes

    near = planner.evaluate("draft", "字" * 100_000, provider, model, max_tokens=4096)
    assert near.status == "warning"


def test_unknown_provider_falls_back_to_default_window():
    planner = BudgetPlanner(Settings())
    report = planner.evaluate("draft", "正文。", "no-such-provider", "any-model")
    assert report.usable_tokens > 0
    assert planner.context_window("no-such-provider", "any") == Settings().default_context_window


def test_thinking_reserve_reduces_usable():
    planner = BudgetPlanner(Settings())
    base = planner.evaluate("draft", "正文。" * 100, "openai", "gpt-4o", max_tokens=1000)
    with_reserve = planner.evaluate(
        "draft", "正文。" * 100, "openai", "gpt-4o", max_tokens=1000, extra_output_reserve=8000
    )
    assert with_reserve.usable_tokens == base.usable_tokens - 8000
