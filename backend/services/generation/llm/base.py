"""OpenAI 兼容 Chat Completions 客户端。

设计要点：
- Provider 差异全部收敛为声明式配置（思考协议、采样参数集合）；
- 传输层可注入，便于测试与替换（默认 httpx 同步实现）；
- API Key 只存在于实例字段，绝不落盘。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from backend.settings import PROVIDERS, Settings, get_settings


class LLMError(Exception):
    def __init__(self, message: str, status_code: int = 0):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class ChatMessage:
    role: str  # system / user / assistant
    content: str


@dataclass
class CompletionRequest:
    messages: list[ChatMessage]
    model: str
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int = 0
    thinking: bool = False
    effort: str = "high"


@dataclass
class CompletionResult:
    text: str = ""
    reasoning: str = ""
    usage: dict[str, Any] = field(default_factory=dict)


class Transport(Protocol):
    def post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int) -> dict[str, Any]:
        ...


class HttpxTransport:
    """默认同步传输；非 2xx 统一抛 LLMError。"""

    def post_json(
        self, url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int
    ) -> dict[str, Any]:
        try:
            response = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        except httpx.HTTPError as exc:
            raise LLMError(f"网络请求失败：{exc}") from exc
        if response.status_code >= 400:
            raise LLMError(
                f"服务商返回错误 {response.status_code}：{response.text[:500]}",
                status_code=response.status_code,
            )
        return response.json()


class ChatClient:
    def __init__(
        self,
        provider_id: str,
        api_key: str,
        transport: Transport | None = None,
        settings: Settings | None = None,
    ):
        if provider_id not in PROVIDERS:
            raise LLMError(f"未知的 AI 服务：{provider_id}")
        if not api_key or not api_key.strip():
            raise LLMError("缺少该服务的访问密钥，请在设置中填写。")
        self.provider_id = provider_id
        self.provider = PROVIDERS[provider_id]
        self.api_key = api_key.strip()
        self.transport = transport or HttpxTransport()
        self.settings = settings or get_settings()

    def complete(self, request: CompletionRequest) -> CompletionResult:
        payload = self._build_payload(request)
        data = self.transport.post_json(
            f"{self.provider.base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload=payload,
            timeout=self.settings.llm_timeout_seconds,
        )
        return self._parse_response(data)

    def _build_payload(self, request: CompletionRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [
                {"role": message.role, "content": message.content} for message in request.messages
            ],
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.max_tokens > 0:
            payload["max_tokens"] = request.max_tokens

        protocol = self.provider.thinking_protocol
        if protocol == "enable_thinking" and request.thinking:
            payload["enable_thinking"] = True
        elif protocol == "effort" and request.thinking:
            payload["reasoning_effort"] = request.effort
        return payload

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> CompletionResult:
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("服务商响应格式异常，未包含正文。") from exc
        content = message.get("content")
        if isinstance(content, list):  # 部分服务返回分段内容
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        usage = data.get("usage") or {}
        return CompletionResult(text=content or "", reasoning=reasoning, usage=dict(usage))
