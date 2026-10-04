"""提示词组装：顺序与预算裁剪。"""
from __future__ import annotations

from backend.services.generation.prompt_builder import PromptBuilder, PromptSegment


def _full_segments() -> list[PromptSegment]:
    return [
        PromptSegment("character", "主角甲，性格沉默。"),
        PromptSegment("background", "海岛背景设定。"),
        PromptSegment("suffix", "章末留悬念。"),
        PromptSegment("example", "范文正文内容，" * 50),
        PromptSegment("plot", "本章剧情走向。"),
        PromptSegment("constraint", "不要使用网络用语。"),
        PromptSegment("previous_article", "上一章正文，" * 100),
        PromptSegment("style_card", "风格卡摘要内容。"),
    ]


def test_sections_in_fixed_order():
    builder = PromptBuilder(_full_segments())
    built = builder.build()
    positions = {
        "背景设定": built.text.index("背景设定"),
        "人物设定": built.text.index("人物设定"),
        "剧情设定": built.text.index("剧情设定"),
        "范例文章": built.text.index("范例文章"),
        "写作约束": built.text.index("写作约束"),
    }
    assert positions["背景设定"] < positions["人物设定"] < positions["剧情设定"]
    assert positions["剧情设定"] < positions["范例文章"] < positions["写作约束"]
    assert built.text.index("上一章正文") < built.text.index("章末留悬念")


def test_no_limit_keeps_everything():
    builder = PromptBuilder(_full_segments())
    built = builder.build()
    assert built.trimmed == []
    assert "网络用语" in built.text


def test_trim_drops_example_before_constraint():
    segments = _full_segments()
    # 预算仅够丢掉范例
    full = PromptBuilder(segments).build()
    limit = full.estimated_tokens - PromptBuilder(
        [s for s in segments if s.kind == "example"]
    ).build().estimated_tokens + 10

    built = PromptBuilder(segments, token_limit=limit).build()
    assert any("范例" in note for note in built.trimmed)
    assert "网络用语" in built.text
    assert "风格参考" in built.text


def test_trim_cascades_to_style_card_then_constraint():
    segments = [
        PromptSegment("background", "背景。" * 200),
        PromptSegment("character", "人物。" * 200),
        PromptSegment("example", "范文。" * 400),
        PromptSegment("style_card", "风格卡。" * 300),
        PromptSegment("constraint", "约束。" * 300),
        PromptSegment("previous_article", "前文。" * 400),
    ]
    full = PromptBuilder(segments).build()
    tight = PromptBuilder(segments, token_limit=int(full.estimated_tokens * 0.35)).build()
    assert any("范例" in note for note in tight.trimmed)
    assert "风格卡。" not in tight.text or "约束。" not in tight.text


def test_previous_article_truncated_not_dropped():
    segments = [
        PromptSegment("background", "背景设定。"),
        PromptSegment("previous_article", "前文内容。" * 2000),
    ]
    built = PromptBuilder(segments, token_limit=3000).build()
    assert "已截断" in " ".join(built.trimmed)
    assert "前文内容。" in built.text  # 保留尾部内容
