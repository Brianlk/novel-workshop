"""生成管线：初稿 →（可选）语言自然化 →（可选）文风参考改写。

每个阶段是独立的可插拔单元；可选阶段失败不终止管线，
最终成稿取最后一个成功阶段的输出。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from backend.services.generation.budget import BudgetPlanner, BudgetReport
from backend.services.generation.llm.base import (
    ChatClient,
    ChatMessage,
    CompletionRequest,
    CompletionResult,
    LLMError,
    Transport,
)
from backend.services.generation.prompt_builder import BuiltPrompt, PromptBuilder, PromptSegment
from backend.settings import GENERATION_SYSTEM_PROMPT, NATURALIZE_PROMPT, Settings, get_settings

ProgressCallback = Callable[[str, str], None]  # (stage, event)


class PipelineError(Exception):
    pass


@dataclass
class GenerationOptions:
    provider_id: str
    model_id: str
    api_key: str
    thinking: bool = False
    effort: str = "high"
    max_tokens: int = 0
    temperature: float | None = None
    top_p: float | None = None
    naturalize: bool = False
    naturalize_prompt: str = ""
    style_rewrite: bool = False
    style_reference_texts: list[str] = field(default_factory=list)


@dataclass
class StageResult:
    stage: str
    status: str  # ok / skipped / failed
    content: str = ""
    prompt: str = ""
    reasoning: str = ""
    error: str = ""
    budget: BudgetReport | None = None


@dataclass
class PipelineResult:
    stages: dict[str, StageResult] = field(default_factory=dict)
    trimmed_segments: list[str] = field(default_factory=list)

    @property
    def final_text(self) -> str:
        for stage in ("style_rewrite", "naturalize", "draft"):
            result = self.stages.get(stage)
            if result and result.status == "ok" and result.content:
                return result.content
        return ""

    @property
    def warnings(self) -> list[str]:
        collected = list(self.trimmed_segments)
        for result in self.stages.values():
            if result.status == "failed":
                collected.append(f"{result.stage} 阶段失败：{result.error}")
            if result.budget and result.budget.notes:
                collected.extend(result.budget.notes)
        return collected


class _Stage:
    name = "base"

    def __init__(self, client: ChatClient, options: GenerationOptions, settings: Settings):
        self.client = client
        self.options = options
        self.settings = settings

    def run(self, context: dict) -> StageResult:  # pragma: no cover - 覆盖由子类实现
        raise NotImplementedError

    def _call(self, messages: list[ChatMessage], progress: ProgressCallback | None) -> CompletionResult:
        request = CompletionRequest(
            messages=messages,
            model=self.options.model_id,
            temperature=self.options.temperature,
            top_p=self.options.top_p,
            max_tokens=self.options.max_tokens,
            thinking=self.options.thinking,
            effort=self.options.effort,
        )
        if progress:
            progress(self.name, "requesting")
        return self.client.complete(request)


class DraftStage(_Stage):
    name = "draft"

    def __init__(
        self,
        client: ChatClient,
        options: GenerationOptions,
        settings: Settings,
        segments: list[PromptSegment],
        planner: BudgetPlanner,
        token_limit: int | None = None,
    ):
        super().__init__(client, options, settings)
        self.segments = segments
        self.planner = planner
        self.token_limit = token_limit

    def run(self, context: dict) -> StageResult:
        builder = PromptBuilder(self.segments, token_limit=self.token_limit)
        built: BuiltPrompt = builder.build()
        context["draft_prompt"] = built.text
        context["trimmed"] = built.trimmed

        budget = self.planner.evaluate(
            stage=self.name,
            input_text=built.text,
            provider_id=self.options.provider_id,
            model_id=self.options.model_id,
            max_tokens=self.options.max_tokens,
        )
        messages = [
            ChatMessage("system", GENERATION_SYSTEM_PROMPT),
            ChatMessage("user", built.text),
        ]
        try:
            result = self._call(messages, context.get("progress"))
        except LLMError as exc:
            raise PipelineError(f"初稿生成失败：{exc}") from exc
        return StageResult(
            stage=self.name,
            status="ok",
            content=result.text,
            prompt=built.text,
            reasoning=result.reasoning,
            budget=budget,
        )


class _RewriteStage(_Stage):
    """二次改写阶段的公共骨架：指令 + 上一版正文。"""

    name = "rewrite"

    def build_instruction(self, context: dict) -> str:
        raise NotImplementedError

    def previous_stage(self, context: dict) -> str:
        raise NotImplementedError

    def run(self, context: dict) -> StageResult:
        previous = context.get("stage_results", {}).get(self.previous_stage(context))
        if not previous or previous.status != "ok" or not previous.content:
            return StageResult(stage=self.name, status="skipped", error="上一阶段无可用正文")

        instruction = self.build_instruction(context)
        messages = [
            ChatMessage("system", GENERATION_SYSTEM_PROMPT),
            ChatMessage("user", instruction),
            ChatMessage("assistant", previous.content),
        ]
        try:
            result = self._call(messages, context.get("progress"))
        except LLMError as exc:
            return StageResult(stage=self.name, status="failed", error=str(exc))
        return StageResult(
            stage=self.name,
            status="ok",
            content=result.text,
            prompt=instruction,
            reasoning=result.reasoning,
        )


class NaturalizeStage(_RewriteStage):
    name = "naturalize"
    previous_name = "draft"

    def previous_stage(self, context: dict) -> str:
        return self.previous_name

    def build_instruction(self, context: dict) -> str:
        custom = self.options.naturalize_prompt.strip()
        return custom or NATURALIZE_PROMPT


class StyleRewriteStage(_RewriteStage):
    name = "style_rewrite"

    def previous_stage(self, context: dict) -> str:
        # 优先取自然化结果，未启用时回退初稿
        return "naturalize" if context_has_ok(context, "naturalize") else "draft"

    def build_instruction(self, context: dict) -> str:
        references = self.options.style_reference_texts
        blocks = "\n\n".join(
            f"【参考片段 {i}】\n{text}" for i, text in enumerate(
                [t for t in references if t.strip()][:5], start=1
            )
        )
        from backend.settings import STYLE_REWRITE_PROMPT

        return (
            f"{STYLE_REWRITE_PROMPT}\n\n"
            "<style_references>\n"
            f"{blocks}\n"
            "</style_references>\n\n"
            "直接输出改写后的全文，不要解释修改过程。"
        )


def context_has_ok(context: dict, stage: str) -> bool:
    result = context.get("stage_results", {}).get(stage)
    return bool(result and result.status == "ok" and result.content)


class GenerationPipeline:
    def __init__(
        self,
        options: GenerationOptions,
        segments: list[PromptSegment],
        transport: Transport | None = None,
        settings: Settings | None = None,
        token_limit: int | None = None,
    ):
        self.settings = settings or get_settings()
        self.options = options
        self.client = ChatClient(
            options.provider_id, options.api_key, transport=transport, settings=self.settings
        )
        self.planner = BudgetPlanner(self.settings)
        self.stages: list[_Stage] = [
            DraftStage(self.client, options, self.settings, segments, self.planner, token_limit)
        ]
        if options.naturalize:
            self.stages.append(NaturalizeStage(self.client, options, self.settings))
        if options.style_rewrite:
            self.stages.append(StyleRewriteStage(self.client, options, self.settings))

    def run(self, progress: ProgressCallback | None = None) -> PipelineResult:
        context: dict = {"progress": progress, "stage_results": {}}
        result = PipelineResult()
        for stage in self.stages:
            if progress:
                progress(stage.name, "start")
            stage_result = stage.run(context)
            context["stage_results"][stage.name] = stage_result
            result.stages[stage.name] = stage_result
            if progress:
                progress(stage.name, stage_result.status)
        result.trimmed_segments = list(context.get("trimmed", []))
        return result
