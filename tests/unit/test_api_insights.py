"""API 测试：看板统计、章节摘要、关系抽取（假传输注入）。"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

import backend.db.entities  # noqa: F401
from backend.app_factory import create_app
from backend.db.base import Base


class FakeTransport:
    def __init__(self, outcome):
        self.outcome = outcome
        self.payloads = []

    def post_json(self, url, headers, payload, timeout):
        self.payloads.append(payload)
        return {"choices": [{"message": {"content": self.outcome}}]}


@pytest.fixture()
def client():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    app = create_app(engine=engine)
    with TestClient(app) as test_client:
        yield test_client
    engine.dispose()


def _inject(client, transport):
    from backend.api.deps import get_llm_transport

    client.app.dependency_overrides[get_llm_transport] = lambda: transport


def _seed_project_with_chapter(client, content="主角在灯塔下与对手谈判。") -> tuple[int, int]:
    project = client.post("/api/projects", json={"name": "洞察书"}).json()
    chapter = client.post(
        "/api/chapters", json={"project_id": project["id"], "title": "第一章", "status": "drafting"}
    ).json()
    if content:
        client.post(
            f"/api/chapters/{chapter['id']}/versions", json={"content": content, "label": "v1"}
        )
    return project["id"], chapter["id"]


def test_progress_endpoint(client):
    project_id, chapter_id = _seed_project_with_chapter(client, content="正文十个字。")
    report = client.get(f"/api/insights/projects/{project_id}/progress")
    assert report.status_code == 200
    body = report.json()
    assert body["chapter_count"] == 1
    assert body["status_counts"]["drafting"] == 1
    assert body["total_words"] == 6
    assert body["recent_versions"] == 1
    assert body["chapters"][0]["id"] == chapter_id

    assert client.get("/api/insights/projects/999/progress").status_code == 404


def test_summary_endpoint_writes_synopsis(client):
    project_id, chapter_id = _seed_project_with_chapter(client)
    _inject(client, FakeTransport("谈判破裂的梗概。"))
    response = client.post(
        f"/api/insights/chapters/{chapter_id}/summary",
        json={"provider_id": "openai", "model_id": "gpt-4o", "api_key": "sk-test"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["synopsis"] == "谈判破裂的梗概。"
    assert body["chunked"] is False
    assert body["budget_reports"][0]["stage"] == "summary"

    chapters = client.get(f"/api/projects/{project_id}/overview").json()["chapters"]
    assert chapters[0]["synopsis"] == "谈判破裂的梗概。"


def test_summary_endpoint_without_key_rejected(client):
    _, chapter_id = _seed_project_with_chapter(client)
    response = client.post(
        f"/api/insights/chapters/{chapter_id}/summary",
        json={"provider_id": "openai", "model_id": "gpt-4o", "api_key": " "},
    )
    assert response.status_code == 422
    assert "密钥" in response.json()["detail"]


def test_summary_endpoint_empty_chapter_rejected(client):
    _, chapter_id = _seed_project_with_chapter(client, content="")
    response = client.post(
        f"/api/insights/chapters/{chapter_id}/summary",
        json={"provider_id": "openai", "model_id": "gpt-4o", "api_key": "sk-test"},
    )
    assert response.status_code == 400
    assert "正文" in response.json()["detail"]


def test_extract_relations_endpoint(client):
    project_id, _ = _seed_project_with_chapter(client, content="主角与对手对峙。")
    model_json = json.dumps(
        {
            "characters": [
                {"name": "主角", "role": "protagonist", "profile": "守塔人"},
                {"name": "对手", "role": "antagonist"},
            ],
            "relations": [
                {"source": "主角", "target": "对手", "kind": "rival", "description": "对峙"}
            ],
        },
        ensure_ascii=False,
    )
    _inject(client, FakeTransport(model_json))
    response = client.post(
        f"/api/insights/projects/{project_id}/extract-relations",
        json={"provider_id": "openai", "model_id": "gpt-4o", "api_key": "sk-test"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["characters_created"] == 2
    assert body["relations_created"] == 1

    overview = client.get(f"/api/projects/{project_id}/overview").json()
    assert {c["name"] for c in overview["characters"]} == {"主角", "对手"}
    assert overview["relations"][0]["kind"] == "rival"


def test_extract_relations_invalid_output_maps_to_400(client):
    project_id, _ = _seed_project_with_chapter(client)
    _inject(client, FakeTransport("不是 JSON"))
    response = client.post(
        f"/api/insights/projects/{project_id}/extract-relations",
        json={"provider_id": "openai", "model_id": "gpt-4o", "api_key": "sk-test"},
    )
    assert response.status_code == 400
