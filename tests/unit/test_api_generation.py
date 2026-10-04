"""API 测试：生成预算预检、管线执行与记录查询（假传输）。"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

import backend.db.entities  # noqa: F401
from backend.app_factory import create_app
from backend.db.base import Base
from backend.services.generation.llm.base import LLMError


class FakeTransport:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.payloads = []

    def post_json(self, url, headers, payload, timeout):
        self.payloads.append(payload)
        if not self.outcomes:
            raise AssertionError("意外的额外调用")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return {"choices": [{"message": {"content": outcome}}]}


@pytest.fixture()
def engine():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture()
def client(engine):
    app = create_app(engine=engine)
    with TestClient(app) as test_client:
        yield test_client


def _template_ids(client) -> list[int]:
    ids = []
    for name, category in (("背景", "background"), ("主角", "character"), ("剧情", "plot")):
        created = client.post(
            "/api/templates", json={"name": name, "category": category, "content": f"{name}内容。"}
        )
        ids.append(created.json()["id"])
    return ids


def _run_payload(client, **overrides) -> dict:
    payload = {
        "provider_id": "openai",
        "model_id": "gpt-4o",
        "api_key": "sk-test",
        "template_ids": _template_ids(client),
        "title": "测试生成",
    }
    payload.update(overrides)
    return payload


def test_preview_budget(client):
    payload = {
        "provider_id": "openai",
        "model_id": "gpt-4o",
        "template_ids": _template_ids(client),
        "previous_article": "前文内容。",
    }
    response = client.post("/api/generation/preview-budget", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prompt_tokens"] > 0
    assert body["stages"][0]["status"] == "safe"


def test_run_generation_full_chain(client):
    transport = FakeTransport(["初稿", "自然化稿", "风格改写稿"])
    client.app.dependency_overrides[_import_transport_dep()] = lambda: transport

    payload = _run_payload(
        client,
        naturalize={"enabled": True},
        style_rewrite={"enabled": True, "reference_texts": ["参考片段。"]},
    )
    response = client.post("/api/generation/run", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["final_text"] == "风格改写稿"
    assert set(body["stages"]) == {"draft", "naturalize", "style_rewrite"}
    assert body["stages"]["style_rewrite"]["status"] == "ok"

    records = client.get("/api/generation/records").json()
    assert len(records) == 1
    assert records[0]["title"] == "测试生成"

    detail = client.get(f"/api/generation/records/{records[0]['id']}").json()
    assert detail["final_text"] == "风格改写稿"
    assert len(detail["stages"]) == 3


def _import_transport_dep():
    from backend.api.deps import get_llm_transport

    return get_llm_transport


def test_run_generation_without_key_rejected(client):
    payload = _run_payload(client, api_key="")
    response = client.post("/api/generation/run", json=payload)
    assert response.status_code == 422
    assert "密钥" in response.json()["detail"]


def test_run_generation_missing_templates(client):
    payload = _run_payload(client, template_ids=[999])
    response = client.post("/api/generation/run", json=payload)
    assert response.status_code == 400


def test_run_generation_no_segments_rejected(client):
    payload = {
        "provider_id": "openai",
        "model_id": "gpt-4o",
        "api_key": "sk-test",
        "template_ids": [],
    }
    response = client.post("/api/generation/run", json=payload)
    assert response.status_code == 400


def test_run_generation_llm_failure_maps_to_502(client):
    transport = FakeTransport([LLMError("网络请求失败")])
    client.app.dependency_overrides[_import_transport_dep()] = lambda: transport

    response = client.post("/api/generation/run", json=_run_payload(client))
    assert response.status_code == 502
    client.app.dependency_overrides.clear()
