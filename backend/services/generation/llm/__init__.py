"""LLM 客户端：声明式 Provider 目录 + OpenAI 兼容请求。"""
from backend.services.generation.llm.base import (
    ChatClient,
    ChatMessage,
    CompletionRequest,
    CompletionResult,
    HttpxTransport,
    LLMError,
)

__all__ = [
    "ChatClient",
    "ChatMessage",
    "CompletionRequest",
    "CompletionResult",
    "HttpxTransport",
    "LLMError",
]
