"""API 基础测试：健康检查、模板、目录、项目/章节/版本。"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

import backend.db.entities  # noqa: F401
from backend.app_factory import create_app
from backend.db.base import Base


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


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_providers_catalog(client):
    providers = client.get("/api/providers").json()
    ids = {p["id"] for p in providers}
    assert {"deepseek", "openai", "moonshot", "gemini"} <= ids
    deepseek = next(p for p in providers if p["id"] == "deepseek")
    assert deepseek["models"][0]["context_window"] > 0


def test_categories(client):
    categories = client.get("/api/categories").json()
    assert {c["id"] for c in categories} == {"character", "background", "plot", "example", "constraint"}


def test_template_crud_flow(client):
    created = client.post(
        "/api/templates",
        json={"name": "主角设定", "category": "character", "content": "沉默的守塔人。"},
    )
    assert created.status_code == 201
    template_id = created.json()["id"]

    listing = client.get("/api/templates", params={"category": "character"}).json()
    assert any(t["id"] == template_id for t in listing)

    patched = client.patch(f"/api/templates/{template_id}", json={"content": "更新后的设定。"})
    assert patched.status_code == 200
    assert patched.json()["content"] == "更新后的设定。"

    assert client.delete(f"/api/templates/{template_id}").status_code == 200
    assert client.get("/api/templates").json() == [] or all(
        t["id"] != template_id for t in client.get("/api/templates").json()
    )


def test_template_validation_errors(client):
    assert client.post("/api/templates", json={"name": "x", "category": "bad", "content": ""}).status_code == 400
    assert client.patch("/api/templates/999", json={"name": "y"}).status_code == 404
    assert client.delete("/api/templates/999").status_code == 404


def test_project_chapter_version_flow(client):
    project = client.post("/api/projects", json={"name": "新书", "summary": "简介"}).json()
    overview = client.get(f"/api/projects/{project['id']}/overview").json()
    assert overview["name"] == "新书"

    chapter = client.post(
        "/api/chapters",
        json={"project_id": project["id"], "title": "第一章", "status": "drafting"},
    ).json()
    assert chapter["word_count"] == 0

    client.post(f"/api/chapters/{chapter['id']}/versions", json={"content": "正文第一版。", "label": "v1"})
    client.post(f"/api/chapters/{chapter['id']}/versions", json={"content": "正文第二版。", "label": "v2"})

    versions = client.get(f"/api/chapters/{chapter['id']}/versions").json()
    assert len(versions) == 2

    detail = client.get(f"/api/chapters/{chapter['id']}/versions/{versions[-1]['id']}").json()
    assert detail["content"] == "正文第二版。"

    overview = client.get(f"/api/projects/{project['id']}/overview").json()
    assert overview["chapters"][0]["word_count"] == len("正文第二版。")


def test_character_relation_flow(client):
    project = client.post("/api/projects", json={"name": "人物书"}).json()
    alice = client.post(
        f"/api/projects/{project['id']}/characters", json={"name": "甲", "aliases": ["阿甲"]}
    ).json()
    bob = client.post(f"/api/projects/{project['id']}/characters", json={"name": "乙"}).json()

    client.post(
        f"/api/projects/{project['id']}/relations",
        json={"source_id": alice["id"], "target_id": bob["id"], "kind": "rival", "description": "宿敌"},
    )

    overview = client.get(f"/api/projects/{project['id']}/overview").json()
    assert len(overview["characters"]) == 2
    assert overview["relations"][0]["source_name"] == "甲"
    assert overview["relations"][0]["kind"] == "rival"


def test_chapter_invalid_status_rejected(client):
    project = client.post("/api/projects", json={"name": "校验"}).json()
    response = client.post(
        "/api/chapters",
        json={"project_id": project["id"], "title": "x", "status": "bogus"},
    )
    assert response.status_code == 400
