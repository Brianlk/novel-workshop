"""Token 预算：保守估算与超限预警。"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from backend.settings import PROVIDERS, Settings, get_settings

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")
_ASCII_WORD = re.compile(r"[A-Za-z0-9_]+")


def estimate_tokens(text: str, settings: Settings | None = None) -> int:
    """不依赖具体厂商 tokenizer 的保守估算：中文≈1/字，西文≈1/4字符。"""
    if not text:
        return 0
    cfg = settings or get_settings()
    cjk = len(_CJK.findall(text))
    ascii_words = _ASCII_WORD.findall(text)
    ascii_tokens = sum(max(1, math.ceil(len(w) / 4)) for w in ascii_words)
    ascii_chars = sum(len(w) for w in ascii_words)
    whitespace = sum(1 for ch in text if ch.isspace())
    other = max(0, len(text) - cjk - ascii_chars - whitespace)
    raw = cjk + ascii_tokens + math.ceil(other / 2)
    return max(1, math.ceil(raw * cfg.estimate_safety_factor))


@dataclass
class BudgetReport:
    stage: str
    input_tokens: int
    usable_tokens: int
    remaining_tokens: int
    usage_ratio: float
    status: str  # safe / warning / over
    notes: list[str] = field(default_factory=list)


class BudgetPlanner:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def context_window(self, provider_id: str, model_id: str) -> int:
        provider = PROVIDERS.get(provider_id)
        if provider:
            for model in provider.models:
                if model.id == model_id:
                    return model.context_window
        return self.settings.default_context_window

    def evaluate(
        self,
        stage: str,
        input_text: str,
        provider_id: str,
        model_id: str,
        max_tokens: int = 0,
        extra_output_reserve: int = 0,
    ) -> BudgetReport:
        cfg = self.settings
        window = self.context_window(provider_id, model_id)
        output_reserve = max_tokens or cfg.default_max_tokens
        usable = max(0, window - output_reserve - cfg.budget_safety_tokens - extra_output_reserve)
        input_tokens = estimate_tokens(input_text, cfg)
        remaining = usable - input_tokens
        ratio = input_tokens / usable if usable else 1.0
        if remaining < 0:
            status = "over"
        elif ratio >= cfg.budget_warning_ratio:
            status = "warning"
        else:
            status = "safe"
        notes: list[str] = []
        if status == "over":
            notes.append("输入超出模型可用上下文，请精简素材或缩短前文。")
        elif status == "warning":
            notes.append("输入已接近模型上下文上限。")
        return BudgetReport(
            stage=stage,
            input_tokens=input_tokens,
            usable_tokens=usable,
            remaining_tokens=remaining,
            usage_ratio=round(ratio, 4),
            status=status,
            notes=notes,
        )
