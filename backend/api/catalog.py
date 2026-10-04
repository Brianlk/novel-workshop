"""服务目录：可用 Provider、模型与模板分类。"""
from __future__ import annotations

from fastapi import APIRouter

from backend.settings import PROVIDERS, TEMPLATE_CATEGORIES

router = APIRouter(tags=["catalog"])


@router.get("/providers")
def list_providers() -> list[dict]:
    return [
        {
            "id": provider.id,
            "name": provider.name,
            "thinking_protocol": provider.thinking_protocol,
            "sampling_params": list(provider.sampling_params),
            "sampling_note": provider.sampling_note,
            "models": [
                {
                    "id": model.id,
                    "name": model.name,
                    "description": model.description,
                    "context_window": model.context_window,
                    "supports_thinking": model.supports_thinking,
                    "thinking_mode": model.thinking_mode,
                }
                for model in provider.models
            ],
        }
        for provider in PROVIDERS.values()
    ]


@router.get("/categories")
def list_categories() -> list[dict]:
    return [dict(category) for category in TEMPLATE_CATEGORIES]
