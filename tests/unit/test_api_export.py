"""API 测试：版本对比 diff、项目导出 Markdown / EPUB。"""
from __future__ import annotations

import io
import zipfile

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


def _seed_project_with_versions(client) -> tuple[int, int, int, int]:
    project = client.post("/api/projects", json={"name": "对比书"}).json()
    chapter = client.post(
        "/api/chapters", json={"project_id": project["id"], "title": "第一章", "status": "drafting"}
    ).json()
    old = client.post(
        f"/api/chapters/{chapter['id']}/versions", json={"content": "旧段落甲。\n\n旧段落乙。", "label": "v1"}
    ).json()
    new = client.post(
        f"/api/chapters/{chapter['id']}/versions",
        json={"content": "旧段落甲。\n\n新段落乙改写。", "label": "v2"},
    ).json()
    return project["id"], chapter["id"], old["id"], new["id"]


def test_version_diff_endpoint(client):
    _, chapter_id, old_id, new_id = _seed_project_with_versions(client)
    response = client.get(f"/api/chapters/{chapter_id}/versions/{old_id}/diff/{new_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["left"]["label"] == "v1"
    assert body["right"]["label"] == "v2"
    hunks = body["hunks"]
    kinds = [h["kind"] for h in hunks]
    assert "equal" in kinds and "replace" in kinds
    replace_hunk = next(h for h in hunks if h["kind"] == "replace")
    assert replace_hunk["old_text"] == "旧段落乙。"
    assert replace_hunk["new_text"] == "新段落乙改写。"
    assert replace_hunk["segments"]  # 行内差异段
    assert any(s["text"] for s in replace_hunk["segments"] if s["kind"] == "insert")
    # 同一版本对比：全部 equal
    same = client.get(f"/api/chapters/{chapter_id}/versions/{old_id}/diff/{old_id}")
    assert all(h["kind"] == "equal" for h in same.json()["hunks"])
    # 跨章节或不存在 -> 404
    assert client.get(f"/api/chapters/{chapter_id}/versions/{old_id}/diff/999").status_code == 404


def test_export_markdown_endpoint(client):
    project_id, _, _, _ = _seed_project_with_versions(client)
    response = client.get(f"/api/export/projects/{project_id}/markdown")
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "对比书.md"
    assert body["content"].startswith("# 对比书")
    assert "新段落乙改写。" in body["content"]


def test_export_epub_endpoint(client):
    project_id, _, _, _ = _seed_project_with_versions(client)
    response = client.get(f"/api/export/projects/{project_id}/epub")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/epub+zip")
    data = response.content
    assert data[:2] == b"PK"
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        assert "mimetype" in bundle.namelist()


def test_export_errors(client):
    empty = client.post("/api/projects", json={"name": "空书"}).json()
    assert client.get(f"/api/export/projects/{empty['id']}/markdown").status_code == 400
    assert client.get(f"/api/export/projects/{empty['id']}/epub").status_code == 400
    assert client.get("/api/export/projects/999/markdown").status_code == 400
