"""文章生成管线：预算、提示词组装、LLM 客户端与可插拔阶段。"""
from backend.services.generation.budget import BudgetPlanner, BudgetReport, estimate_tokens
from backend.services.generation.pipeline import (
    GenerationOptions,
    GenerationPipeline,
    PipelineResult,
    StageResult,
)
from backend.services.generation.prompt_builder import PromptBuilder, PromptSegment

__all__ = [
    "BudgetPlanner",
    "BudgetReport",
    "GenerationOptions",
    "GenerationPipeline",
    "PipelineResult",
    "PromptBuilder",
    "PromptSegment",
    "StageResult",
    "estimate_tokens",
]
