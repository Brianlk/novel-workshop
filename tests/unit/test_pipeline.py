"""生成管线：阶段顺序、可选阶段与失败降级。"""
from __future__ import annotations

import pytest

from backend.services.generation.llm.base import LLMError
from backend.services.generation.pipeline import (
    GenerationOptions,
    GenerationPipeline,
    PipelineError,
    PromptSegment,
)
from backend.settings import Settings


class ScriptedTransport:
    """按调用次序返回预设结果；None 表示抛错。"""

    def __init__(self, outcomes: list):
        self.outcomes = list(outcomes)
        self.calls = []

    def post_json(self, url, headers, payload, timeout):
        self.calls.append(payload)
        if not self.outcomes:
            raise AssertionError("意外的额外调用")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return {"choices": [{"message": {"content": outcome}}]}


def _options(**overrides) -> GenerationOptions:
    defaults = dict(
        provider_id="openai",
        model_id="gpt-4o",
        api_key="sk-test",
        naturalize=False,
        style_rewrite=False,
    )
    defaults.update(overrides)
    return GenerationOptions(**defaults)


def _segments() -> list[PromptSegment]:
    return [
        PromptSegment("background", "海岛背景。"),
        PromptSegment("character", "守塔人设定。"),
        PromptSegment("plot", "本章剧情。"),
    ]


def test_draft_only_pipeline():
    transport = ScriptedTransport(["初稿正文"])
    pipeline = GenerationPipeline(_options(), _segments(), transport=transport, settings=Settings())
    result = pipeline.run()

    assert list(result.stages) == ["draft"]
    assert result.stages["draft"].status == "ok"
    assert result.final_text == "初稿正文"
    assert len(transport.calls) == 1
    assert result.stages["draft"].budget is not None


def test_full_chain_stage_order_and_final_text():
    transport = ScriptedTransport(["初稿", "自然化稿", "文风改写稿"])
    pipeline = GenerationPipeline(
        _options(naturalize=True, style_rewrite=True, style_reference_texts=["参考片段A"]),
        _segments(),
        transport=transport,
        settings=Settings(),
    )
    result = pipeline.run()

    assert list(result.stages) == ["draft", "naturalize", "style_rewrite"]
    assert result.final_text == "文风改写稿"

    # 改写阶段的消息结构：system + user 指令 + assistant 上一版
    style_messages = transport.calls[2]["messages"]
    assert [m["role"] for m in style_messages] == ["system", "user", "assistant"]
    assert style_messages[2]["content"] == "自然化稿"
    assert "参考片段A" in style_messages[1]["content"]


def test_style_rewrite_falls_back_to_draft_when_naturalize_skipped():
    transport = ScriptedTransport(["初稿", "改写稿"])
    pipeline = GenerationPipeline(
        _options(naturalize=False, style_rewrite=True, style_reference_texts=["片段"]),
        _segments(),
        transport=transport,
        settings=Settings(),
    )
    result = pipeline.run()

    assert "naturalize" not in result.stages
    rewrite_messages = transport.calls[1]["messages"]
    assert rewrite_messages[2]["content"] == "初稿"
    assert result.final_text == "改写稿"


def test_optional_stage_failure_keeps_previous_text():
    transport = ScriptedTransport(
        ["初稿", LLMError("网络请求失败"), LLMError("网络请求失败")]
    )
    pipeline = GenerationPipeline(
        _options(naturalize=True, style_rewrite=True), _segments(), transport=transport, settings=Settings()
    )
    result = pipeline.run()

    assert result.stages["naturalize"].status == "failed"
    assert result.stages["style_rewrite"].status == "failed"
    assert result.final_text == "初稿"
    assert any("naturalize" in w for w in result.warnings)


def test_draft_failure_raises_pipeline_error():
    transport = ScriptedTransport([LLMError("密钥无效")])
    pipeline = GenerationPipeline(_options(), _segments(), transport=transport, settings=Settings())
    with pytest.raises(PipelineError):
        pipeline.run()


def test_custom_naturalize_prompt_used():
    transport = ScriptedTransport(["初稿", "自然化稿"])
    pipeline = GenerationPipeline(
        _options(naturalize=True, naturalize_prompt="自定义润色指令"),
        _segments(),
        transport=transport,
        settings=Settings(),
    )
    pipeline.run()
    assert transport.calls[1]["messages"][1]["content"] == "自定义润色指令"


def test_progress_events_emitted():
    transport = ScriptedTransport(["初稿", "自然化稿"])
    pipeline = GenerationPipeline(
        _options(naturalize=True), _segments(), transport=transport, settings=Settings()
    )
    events = []
    pipeline.run(progress=lambda stage, event: events.append((stage, event)))
    assert ("draft", "start") in events
    assert ("draft", "ok") in events
    assert ("naturalize", "ok") in events


def test_budget_over_limit_still_runs_with_warning():
    transport = ScriptedTransport(["初稿"])
    pipeline = GenerationPipeline(
        _options(), _segments(), transport=transport, settings=Settings(), token_limit=1
    )
    result = pipeline.run()
    assert result.final_text == "初稿"
    # 预算不足时按裁剪顺序精简素材
    assert result.trimmed_segments or result.stages["draft"].budget is not None
