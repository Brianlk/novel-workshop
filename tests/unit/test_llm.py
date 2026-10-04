"""LLM 客户端：声明式 Provider、思考协议与响应解析。"""
from __future__ import annotations

import pytest

from backend.services.generation.llm.base import (
    ChatClient,
    ChatMessage,
    CompletionRequest,
    LLMError,
)
from backend.settings import PROVIDERS, Settings


class FakeTransport:
    def __init__(self, response=None, error=None):
        self.calls = []
        self.response = response or {"choices": [{"message": {"content": "正文"}}]}
        self.error = error

    def post_json(self, url, headers, payload, timeout):
        self.calls.append({"url": url, "headers": headers, "payload": payload, "timeout": timeout})
        if self.error:
            raise self.error
        return self.response


def _request(thinking=False, effort="high"):
    return CompletionRequest(
        messages=[ChatMessage("user", "写一段")],
        model="any",
        thinking=thinking,
        effort=effort,
    )


def test_requires_known_provider_and_key():
    with pytest.raises(LLMError):
        ChatClient("nope", "key")
    with pytest.raises(LLMError):
        ChatClient("openai", "   ")


def test_effort_protocol_payload():
    transport = FakeTransport()
    client = ChatClient("deepseek", "sk-test", transport=transport, settings=Settings())
    client.complete(_request(thinking=True, effort="low"))
    payload = transport.calls[0]["payload"]
    assert payload["reasoning_effort"] == "low"
    assert payload["model"] == "any"


def test_enable_thinking_protocol_payload():
    transport = FakeTransport()
    client = ChatClient("siliconflow", "sk-test", transport=transport, settings=Settings())
    client.complete(_request(thinking=True))
    payload = transport.calls[0]["payload"]
    assert payload["enable_thinking"] is True
    assert "reasoning_effort" not in payload


def test_reasoning_field_protocol_has_no_request_flag():
    transport = FakeTransport()
    client = ChatClient("moonshot", "sk-test", transport=transport, settings=Settings())
    client.complete(_request(thinking=True))
    payload = transport.calls[0]["payload"]
    assert "enable_thinking" not in payload
    assert "reasoning_effort" not in payload


def test_thinking_off_sends_no_protocol_fields():
    transport = FakeTransport()
    client = ChatClient("deepseek", "sk-test", transport=transport, settings=Settings())
    client.complete(_request(thinking=False))
    payload = transport.calls[0]["payload"]
    assert "reasoning_effort" not in payload


def test_authorization_header_and_url():
    transport = FakeTransport()
    provider = PROVIDERS["openai"]
    client = ChatClient("openai", "sk-abc", transport=transport, settings=Settings())
    client.complete(_request())
    call = transport.calls[0]
    assert call["url"] == f"{provider.base_url}/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-abc"


def test_response_parsing_with_reasoning():
    transport = FakeTransport(
        response={
            "choices": [
                {"message": {"content": "正文内容", "reasoning_content": "思考过程"}}
            ],
            "usage": {"total_tokens": 100},
        }
    )
    client = ChatClient("moonshot", "sk-test", transport=transport, settings=Settings())
    result = client.complete(_request())
    assert result.text == "正文内容"
    assert result.reasoning == "思考过程"
    assert result.usage == {"total_tokens": 100}


def test_segmented_content_response():
    transport = FakeTransport(
        response={"choices": [{"message": {"content": [{"type": "text", "text": "A"}, {"text": "B"}]}}]}
    )
    client = ChatClient("openai", "sk-test", transport=transport, settings=Settings())
    assert client.complete(_request()).text == "AB"


def test_error_response_raises_llm_error():
    transport = FakeTransport(error=LLMError("服务商返回错误 401：无效密钥", status_code=401))
    client = ChatClient("openai", "sk-bad", transport=transport, settings=Settings())
    with pytest.raises(LLMError) as exc_info:
        client.complete(_request())
    assert exc_info.value.status_code == 401


def test_malformed_response_raises_llm_error():
    transport = FakeTransport(response={"unexpected": True})
    client = ChatClient("openai", "sk-test", transport=transport, settings=Settings())
    with pytest.raises(LLMError):
        client.complete(_request())
