"""文风分类 API 单元测试（内存 SQLite，不触碰真实用户数据库）。"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

import backend.db.entities  # noqa: F401
from backend.app_factory import create_app
from backend.db.base import Base
from backend.ml.artifacts import ArtifactStore
from backend.ml.elm import ELM
from backend.ml.features_vec import FEATURE_DIM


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


@pytest.fixture()
def trained_model_dir(tmp_path):
    rng = np.random.default_rng(7)
    X = rng.uniform(0, 5, size=(12, FEATURE_DIM))
    y = np.array([0, 1] * 6)
    model = ELM(n_hidden=8, seed=7).fit(X, y)
    ArtifactStore(tmp_path).save_model(
        model, {"test_accuracy": 1.0, "classes": ["吴承恩", "施耐庵"]}
    )
    return tmp_path


def _fake_transport(text: str):
    return SimpleNamespace(
        post_json=lambda url, headers, payload, timeout: {
            "choices": [{"message": {"content": text}}]
        }
    )


def _pipeline_payload(artifacts_dir, **overrides):
    payload = {
        "text": "天空阴沉，他感到压力。",
        "provider_id": "deepseek",
        "model": "deepseek-v4-flash",
        "api_key": "test-key",
        "artifacts_dir": str(artifacts_dir),
    }
    payload.update(overrides)
    return payload


def test_classify_health(client):
    response = client.get("/api/classify/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["feature_dim"] == 27
    assert len(body["feature_order"]) == 27


def test_providers_catalog_for_dropdown(client):
    providers = client.get("/api/providers").json()
    assert isinstance(providers, list) and providers
    assert {"deepseek", "openai", "moonshot", "gemini"} <= {p["id"] for p in providers}
    assert all(p["models"] for p in providers)


def test_predict_empty_text_returns_422(client):
    response = client.post("/api/classify/predict", json={"text": "   "})
    assert response.status_code == 422


def test_predict_untrained_model_returns_503(client, tmp_path):
    response = client.post(
        "/api/classify/predict",
        json={"text": "天空阴沉，他感到压力。", "artifacts_dir": str(tmp_path / "missing")},
    )
    assert response.status_code == 503


def test_predict_success(client, trained_model_dir):
    response = client.post("/api/classify/predict", json={"text": "天空阴沉，他感到压力。", "artifacts_dir": str(trained_model_dir)})
    assert response.status_code == 200
    body = response.json()
    assert body["feature_dim"] == 27
    assert body["class_names"] == ["吴承恩", "施耐庵"]
    assert body["predicted_author"] in {"吴承恩", "施耐庵"}
    assert body["predicted_index"] in {0, 1}
    assert body["author"] == body["predicted_author"]
    assert set(body["probabilities"]) == {"吴承恩", "施耐庵"}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)


def test_predict_fallback_to_index_without_metrics(client, tmp_path):
    rng = np.random.default_rng(7)
    X = rng.uniform(0, 5, size=(12, FEATURE_DIM))
    y = np.array([0, 1] * 6)
    ELM(n_hidden=8, seed=7).fit(X, y).save(tmp_path / "style_elm.npz")
    response = client.post(
        "/api/classify/predict",
        json={"text": "天空阴沉，他感到压力。", "artifacts_dir": str(tmp_path)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["class_names"] is None
    assert body["predicted_author"] in {"0", "1"}
    assert body["predicted_index"] in {0, 1}
    assert set(body["probabilities"]) == {"0", "1"}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)


def test_pipeline_validation_errors(client, trained_model_dir):
    assert client.post("/api/classify/style-pipeline", json=_pipeline_payload(trained_model_dir, text="  ")).status_code == 422
    assert client.post("/api/classify/style-pipeline", json=_pipeline_payload(trained_model_dir, provider_id="unregistered")).status_code == 422
    assert client.post("/api/classify/style-pipeline", json=_pipeline_payload(trained_model_dir, api_key="")).status_code == 422


def test_pipeline_llm_empty_text_returns_502(client, trained_model_dir):
    client.app.state.llm_transport = _fake_transport("")
    response = client.post("/api/classify/style-pipeline", json=_pipeline_payload(trained_model_dir))
    assert response.status_code == 502
    assert "正文为空" in response.json()["detail"]


def test_pipeline_success_and_graceful_chart_degradation(client, trained_model_dir):
    client.app.state.llm_transport = _fake_transport("这是一段生成的中文正文。")
    response = client.post("/api/classify/style-pipeline", json=_pipeline_payload(trained_model_dir))
    assert response.status_code == 200
    body = response.json()
    assert body["generated_text"] == "这是一段生成的中文正文。"
    assert body["class_names"] == ["吴承恩", "施耐庵"]
    assert body["original_author"] in {"吴承恩", "施耐庵"}
    assert body["generated_author"] in {"吴承恩", "施耐庵"}
    assert body["author"] == body["original_author"]
    assert set(body["original_probabilities"]) == {"吴承恩", "施耐庵"}
    assert set(body["generated_probabilities"]) == {"吴承恩", "施耐庵"}
    assert "模仿" in body["prompt"]
    # matplotlib 缺失时允许优雅降级，不应导致崩溃
    assert body["radar_image"] is not None or body["radar_error"] is not None


def test_load_model_called_once(client, trained_model_dir, monkeypatch):
    from backend.api import style_classifier as sc

    calls = {"count": 0}
    original_load = ELM.load.__func__

    def counting_load(cls, path):
        calls["count"] += 1
        return original_load(cls, path)

    sc._load_model.cache_clear()
    monkeypatch.setattr(ELM, "load", classmethod(counting_load))
    try:
        payload = {"text": "天空阴沉，他感到压力。", "artifacts_dir": str(trained_model_dir)}
        assert client.post("/api/classify/predict", json=payload).status_code == 200
        assert client.post("/api/classify/predict", json=payload).status_code == 200
        assert calls["count"] == 1
    finally:
        sc._load_model.cache_clear()
