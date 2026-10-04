"""API 测试：风格卡与文风语料全流程。"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

import backend.db.entities  # noqa: F401
from backend.app_factory import create_app
from backend.db.base import Base

LONG_TEXT = (
    "暮色顺着山脊漫下来的时候，远处海面上最后一点光也熄灭了，只剩下灯塔每隔十几秒钟转过去的一道白影，"
    "在浓得化不开的雾里显得格外单薄而遥远。守塔的人始终没有说话，海面安静得像一块铁。\n\n"
) * 12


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


def _create_template(client, category="example", content=LONG_TEXT) -> int:
    return client.post(
        "/api/templates", json={"name": "范例", "category": category, "content": content}
    ).json()["id"]


def test_style_card_analyze_and_fetch(client):
    template_id = _create_template(client)
    created = client.post(f"/api/style-cards/{template_id}")
    assert created.status_code == 201
    card = created.json()
    assert card["status"] == "ready"
    assert card["card"]["char_count"] == len(LONG_TEXT)
    assert card["excerpts"]

    fetched = client.get(f"/api/style-cards/{template_id}")
    assert fetched.status_code == 200
    assert fetched.json()["card"]["scenes"]


def test_style_card_only_for_example_templates(client):
    template_id = _create_template(client, category="character")
    assert client.post(f"/api/style-cards/{template_id}").status_code == 400


def test_style_card_missing_template(client):
    assert client.post("/api/style-cards/999").status_code == 404
    assert client.get("/api/style-cards/999").status_code == 404


def test_corpus_upload_index_retrieve_flow(client):
    corpus = client.post("/api/corpora", json={"name": "文风库A"}).json()
    corpus_id = corpus["id"]

    upload = client.post(
        f"/api/corpora/{corpus_id}/documents",
        files={"file": ("sample.txt", LONG_TEXT.encode("utf-8"), "text/plain")},
    )
    assert upload.status_code == 200
    assert upload.json()["imported_chunks"] >= 1
    assert upload.json()["index_status"] == "imported"

    indexed = client.post(f"/api/corpora/{corpus_id}/index")
    assert indexed.status_code == 200
    assert indexed.json()["index_status"] == "indexed"

    retrieve = client.post(
        f"/api/corpora/{corpus_id}/retrieve",
        json={"query_text": "清晨的雾还没有散，山道两旁的草叶上凝着水珠。", "limit": 3},
    )
    assert retrieve.status_code == 200
    results = retrieve.json()["results"]
    assert 1 <= len(results) <= 3
    assert all("content" in r for r in results)


def test_corpus_retrieve_before_index_rejected(client):
    corpus = client.post("/api/corpora", json={"name": "未索引"}).json()
    client.post(
        f"/api/corpora/{corpus['id']}/documents",
        files={"file": ("a.txt", LONG_TEXT.encode("utf-8"), "text/plain")},
    )
    response = client.post(
        f"/api/corpora/{corpus['id']}/retrieve", json={"query_text": "测试文本。"}
    )
    assert response.status_code == 400


def test_corpus_upload_rejects_bad_format(client):
    corpus = client.post("/api/corpora", json={"name": "格式库"}).json()
    response = client.post(
        f"/api/corpora/{corpus['id']}/documents",
        files={"file": ("doc.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert response.status_code == 400


def test_corpus_delete(client):
    corpus = client.post("/api/corpora", json={"name": "待删"}).json()
    assert client.delete(f"/api/corpora/{corpus['id']}").status_code == 200
    assert client.get("/api/corpora").json() == []
