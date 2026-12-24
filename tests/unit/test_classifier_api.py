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


def test_pipeline_success_and_graceful_chart_degradation(client, trained_model_dir, monkeypatch):
    from backend.api import style_classifier as sc

    corpus_dir = trained_model_dir / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "吴承恩.txt").write_text("吴承恩范文片段：山风掠过松林，石阶上留下斑驳的影子。", encoding="utf-8")
    (corpus_dir / "施耐庵.txt").write_text("施耐庵范文片段：雪落在破庙的檐角，屋内炉火将熄未熄。", encoding="utf-8")
    monkeypatch.setattr(sc, "_default_corpus_dir", lambda: corpus_dir)

    client.app.state.llm_transport = _fake_transport("这是一段生成的中文正文。" * 40)
    source_text = "那夜风雨大作，他独自坐在窗前，想起多年前的那场离别。"
    response = client.post(
        "/api/classify/style-pipeline",
        json=_pipeline_payload(trained_model_dir, text=source_text, requirement="续写主人公的回忆，突出孤寂感"),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["generated_text"] == "这是一段生成的中文正文。" * 40
    assert body["class_names"] == ["吴承恩", "施耐庵"]
    assert body["original_author"] in {"吴承恩", "施耐庵"}
    assert body["generated_author"] in {"吴承恩", "施耐庵"}
    assert body["author"] == body["original_author"]
    assert set(body["original_probabilities"]) == {"吴承恩", "施耐庵"}
    assert set(body["generated_probabilities"]) == {"吴承恩", "施耐庵"}
    # 提示词必须包含输入原文、识别出的作者风格与用户写作要求
    assert source_text in body["prompt"]
    assert "续写主人公的回忆，突出孤寂感" in body["prompt"]
    assert body["original_author"] in body["prompt"]
    # 参考片段兜底来自 data/corpus/<作者>.txt
    assert body["references"]
    assert any("范文片段" in ref for ref in body["references"])
    # 雷达图返回 /reports/ 开头的浏览器可访问 URL，或给出明确错误
    assert body["radar_image"] is None or body["radar_image"].startswith("/reports/")
    if body["radar_image"]:
        assert client.get(body["radar_image"]).status_code == 200
        from pathlib import Path

        Path("reports", body["radar_image"].rsplit("/", 1)[-1]).unlink(missing_ok=True)
    else:
        assert body["radar_error"]


def test_pipeline_default_requirement_and_source_truncation(client, trained_model_dir, monkeypatch):
    from backend.api import style_classifier as sc

    monkeypatch.setattr(sc, "_default_corpus_dir", lambda: trained_model_dir / "nonexistent")
    client.app.state.llm_transport = _fake_transport("生成的正文。")
    long_text = "甲" * 2200
    response = client.post(
        "/api/classify/style-pipeline",
        json=_pipeline_payload(trained_model_dir, text=long_text),
    )
    assert response.status_code == 200
    body = response.json()
    assert "600-800 字" in body["prompt"]
    assert "甲" * 1500 in body["prompt"]
    assert "甲" * 1501 not in body["prompt"]
    assert body["references"] == []


def test_style_guidance_and_effective_requirement():
    from backend.api import style_classifier as sc

    luo = sc._style_guidance("罗贯中")
    assert "史传叙事" in luo and "一整段" in luo
    assert "禁止使用" in luo and "句号和分号" in luo
    assert "对白占比低" not in luo
    sn = sc._style_guidance("施耐庵")
    assert "动作叙事" in sn and "长句占比不超过三成半" in sn
    assert "现代代词控制在约 14/千字" in sn and "对白占比约三成" in sn
    wu = sc._style_guidance("吴承恩")
    assert "章回体" in wu and "神魔志怪" in wu
    assert "不用逗号" in wu and "每段约 10-12 句" in wu
    assert "诗词" in wu and "人物对白" in wu
    assert "长句铺陈" in sc._style_guidance("曹雪芹")
    assert sc._style_guidance("未知作者")

    # 未指定篇幅时默认 600-800 字
    assert "600-800 字" in sc._effective_requirement(None)
    assert "600-800 字" in sc._effective_requirement("续写结局")
    # 用户已指定篇幅时保留用户要求
    assert sc._effective_requirement("写 400-500 字收尾") == "写 400-500 字收尾"


def test_evaluate_consistency_strict_top1():
    from backend.api import style_classifier as sc

    base = np.zeros(FEATURE_DIM)
    same = np.ones(FEATURE_DIM)

    # top1 为目标作者：通过
    ok, reason, prob, cos, rank = sc._evaluate_consistency(
        "罗贯中", {"罗贯中": 0.41, "施耐庵": 0.40, "吴承恩": 0.10, "曹雪芹": 0.09}, base, base, "罗贯中"
    )
    assert ok is True and "ELM top1 为目标作者 罗贯中(41.0%)" in reason
    assert prob == pytest.approx(0.41) and rank == 1

    # target_prob 高（0.335 >= 0.25）但 top1 是曹雪芹：一律不得通过
    ok, reason, prob, cos, rank = sc._evaluate_consistency(
        "施耐庵", {"曹雪芹": 0.373, "施耐庵": 0.335, "吴承恩": 0.152, "罗贯中": 0.140}, base, same, "曹雪芹"
    )
    assert ok is False
    assert "ELM top1 为 曹雪芹(37.3%)" in reason and "非目标作者 施耐庵(33.5%)" in reason
    assert prob == pytest.approx(0.335) and rank == 2 and cos == pytest.approx(0.0)

    # cosine>=0.85、排名前2、差值<=0.15，但 top1 是别人：不得通过
    ok, reason, prob, cos, rank = sc._evaluate_consistency(
        "施耐庵", {"曹雪芹": 0.40, "施耐庵": 0.33, "吴承恩": 0.15, "罗贯中": 0.12}, same, same * 0.9, "曹雪芹"
    )
    assert ok is False and "ELM top1 为 曹雪芹(40.0%)" in reason
    assert prob == pytest.approx(0.33) and cos == pytest.approx(1.0) and rank == 2

    # generated_author 与分布 top1 不一致时也不得通过
    ok, reason, prob, cos, _ = sc._evaluate_consistency(
        "施耐庵", {"曹雪芹": 0.60, "施耐庵": 0.30, "吴承恩": 0.06, "罗贯中": 0.04}, base, same, "施耐庵"
    )
    assert ok is False and "非目标作者 施耐庵(30.0%)" in reason


def _cleanup_radar(body):
    from pathlib import Path

    if body.get("radar_image"):
        Path("reports", body["radar_image"].rsplit("/", 1)[-1]).unlink(missing_ok=True)


def test_pipeline_retry_when_generated_author_mismatches(client, trained_model_dir, monkeypatch):
    from backend.api import style_classifier as sc

    corpus_dir = trained_model_dir / "lumu_corpus"
    corpus_dir.mkdir()
    (corpus_dir / "吴承恩.txt").write_text(
        "却说那大圣按住云头，睁火眼金睛看时，只见一派奇山异水，"
        "松柏森森，瑶草琪花，端的别是一洞天。" * 20,
        encoding="utf-8",
    )
    monkeypatch.setattr(sc, "_default_corpus_dir", lambda: corpus_dir)

    source_text = "却说天下大势，分久必合，合久必分，自秦汉以来，多少兴亡。"
    # 第一版：现代代词高、段落碎、问号多，被识别为施耐庵且余弦低
    wrong_version = (
        "我告诉你，你怎么还不明白？他自己都不肯走，我们又能怎样？\n\n"
        "这事儿太奇怪了，那家伙到底想干什么？你说呢！"
    )
    # 第二版：单段、无现代代词、句号分号密集，与原文特征接近
    corrected_version = (
        "却说天下大势，分久必合，合久必分；自秦汉以来，多少兴亡，皆由乱而生，"
        "因治而散；诸侯各据一方，彼此攻伐不息，遂使生民涂炭，史册所载，历历可考；"
        "至若桓灵失政，宦官擅权，朝纲既坏，四方遂起兵戈。"
    )
    responses = [wrong_version, corrected_version]
    prompts: list[str] = []
    calls = {"count": 0}

    def retry_transport(url, headers, payload, timeout):
        prompts.append(payload["messages"][0]["content"])
        content = responses[min(calls["count"], len(responses) - 1)]
        calls["count"] += 1
        return {"choices": [{"message": {"content": content}}]}

    client.app.state.llm_transport = SimpleNamespace(post_json=retry_transport)

    def fake_predict_style(model, text, class_names=None):
        if text == source_text or text == corrected_version:
            return "吴承恩", 0, {"吴承恩": 0.9, "施耐庵": 0.1}
        return "施耐庵", 1, {"吴承恩": 0.12, "施耐庵": 0.88}

    monkeypatch.setattr(sc, "_predict_style", fake_predict_style)
    response = client.post(
        "/api/classify/style-pipeline",
        json=_pipeline_payload(trained_model_dir, text=source_text),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["original_author"] == "吴承恩"
    assert calls["count"] == 2
    assert body["retry_used"] is True
    assert body["attempts"] == 2
    assert body["generated_text"] == corrected_version
    assert body["generated_author"] == body["original_author"]
    assert body["style_consistent"] is True
    assert "ELM top1 为目标作者 吴承恩(90.0%)" in body["consistency_reason"]
    assert body["target_author_prob"] == pytest.approx(0.9)
    assert "600-800 字" in prompts[0] and "600-800 字" in prompts[1]
    # 定量反馈包含具体特征数值与目标均值
    feedback = body["retry_feedback"]
    assert feedback and "上一版被识别为 施耐庵" in feedback
    assert "func.pronoun_k=" in feedback and "（目标≈" in feedback
    assert feedback.count("（目标≈") == 4  # Top 4 偏差维度均带具体数值
    assert "不用逗号" in feedback and "章回体" in feedback and "600-800 字" in feedback
    assert feedback in prompts[1]
    _cleanup_radar(body)


def test_pipeline_wu_cosine_high_but_top1_other_must_fail(client, trained_model_dir, monkeypatch):
    """吴承恩场景：cosine>=0.85 但 target_prob 低、top1 施耐庵，不得通过且触发定量重试。"""
    from backend.api import style_classifier as sc

    corpus_dir = trained_model_dir / "wu_corpus"
    corpus_dir.mkdir()
    (corpus_dir / "吴承恩.txt").write_text(
        "行者道：“师父啊莫怕。”三藏道：“徒弟们仔细。”" * 20,
        encoding="utf-8",
    )
    monkeypatch.setattr(sc, "_default_corpus_dir", lambda: corpus_dir)

    source_text = "行者道：“师父莫虑，待我降妖。”三藏合掌称谢。"
    wrong = "我告诉你，你怎么还不明白？他自己都不肯走，我们又能怎样？"
    corrected = "行者道：“师父莫怕。”八戒道：“且看老猪结果这妖精。”三藏闻言大喜。"
    responses = [wrong, corrected]
    prompts: list[str] = []
    calls = {"count": 0}

    def transport(url, headers, payload, timeout):
        prompts.append(payload["messages"][0]["content"])
        content = responses[min(calls["count"], len(responses) - 1)]
        calls["count"] += 1
        return {"choices": [{"message": {"content": content}}]}

    client.app.state.llm_transport = SimpleNamespace(post_json=transport)

    def fake_predict_style(model, text, class_names=None):
        if text == source_text:
            return "吴承恩", 0, {"吴承恩": 0.9, "施耐庵": 0.1}
        if text == corrected:
            return "吴承恩", 0, {"吴承恩": 0.45, "施耐庵": 0.35, "罗贯中": 0.10, "曹雪芹": 0.10}
        # 第一版：施耐庵 47.0%，吴承恩 18.1%
        return "施耐庵", 1, {"施耐庵": 0.470, "罗贯中": 0.180, "吴承恩": 0.181, "曹雪芹": 0.169}

    monkeypatch.setattr(sc, "_predict_style", fake_predict_style)
    # 强制原文与生成文余弦 >= 0.85，验证仅余弦接近不足以通过
    monkeypatch.setattr(sc, "_cosine_similarity", lambda a, b: 0.931)
    response = client.post(
        "/api/classify/style-pipeline",
        json=_pipeline_payload(trained_model_dir, text=source_text),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["original_author"] == "吴承恩"
    assert body["vector_cosine"] == pytest.approx(0.931)
    assert calls["count"] == 2
    assert body["retry_used"] is True
    assert body["attempts"] == 2
    assert body["style_consistent"] is True
    # 定量反馈针对吴承恩偏差维度并含章回体/零逗号指令
    feedback = body["retry_feedback"]
    assert feedback and "上一版被识别为 施耐庵" in feedback
    assert "目标概率 18.1%" in feedback
    assert "（目标≈" in feedback and "不用逗号" in feedback
    assert "章回体" in feedback and "600-800 字" in feedback
    assert feedback in prompts[1]
    _cleanup_radar(body)


def test_pipeline_wu_only_cosine_no_retry_pass_forbidden(client, trained_model_dir, monkeypatch):
    """两版都仅靠余弦接近、目标概率低且 top1 施耐庵时，重试后仍 False。"""
    from backend.api import style_classifier as sc

    monkeypatch.setattr(sc, "_default_corpus_dir", lambda: trained_model_dir / "nonexistent")
    calls = {"count": 0}

    def transport(url, headers, payload, timeout):
        calls["count"] += 1
        return {"choices": [{"message": {"content": "却说那怪飞舞而来，行者举棒相迎。"}}]}

    client.app.state.llm_transport = SimpleNamespace(post_json=transport)
    source_text = "行者道：“师父莫虑。”"
    monkeypatch.setattr(
        sc,
        "_predict_style",
        lambda model, text, class_names=None: (
            ("吴承恩", 0, {"吴承恩": 0.9, "施耐庵": 0.1})
            if text == source_text
            else ("施耐庵", 1, {"施耐庵": 0.470, "罗贯中": 0.180, "吴承恩": 0.181, "曹雪芹": 0.169})
        ),
    )
    monkeypatch.setattr(sc, "_cosine_similarity", lambda a, b: 0.931)
    response = client.post(
        "/api/classify/style-pipeline",
        json=_pipeline_payload(trained_model_dir, text=source_text),
    )
    assert response.status_code == 200
    body = response.json()
    assert calls["count"] == 2
    assert body["retry_used"] is True and body["attempts"] == 2
    assert body["style_consistent"] is False
    assert "ELM top1 为 施耐庵(47.0%)" in body["consistency_reason"]
    assert "非目标作者 吴承恩(18.1%)" in body["consistency_reason"]
    assert body["generated_author"] == "施耐庵"
    _cleanup_radar(body)


def test_pipeline_retry_still_inconsistent_returns_false(client, trained_model_dir, monkeypatch):
    from backend.api import style_classifier as sc

    monkeypatch.setattr(sc, "_default_corpus_dir", lambda: trained_model_dir / "nonexistent")
    bad = "我告诉你，你怎么还不明白？他自己都不肯走，我们又能怎样？"
    calls = {"count": 0}

    def bad_transport(url, headers, payload, timeout):
        calls["count"] += 1
        return {"choices": [{"message": {"content": bad}}]}

    client.app.state.llm_transport = SimpleNamespace(post_json=bad_transport)
    source_text = "却说群雄逐鹿，天下大势分久必合。"

    def fake_predict_style(model, text, class_names=None):
        if text == source_text:
            return "吴承恩", 0, {"吴承恩": 0.9, "施耐庵": 0.1}
        return "施耐庵", 1, {"吴承恩": 0.05, "施耐庵": 0.95}

    monkeypatch.setattr(sc, "_predict_style", fake_predict_style)
    response = client.post(
        "/api/classify/style-pipeline",
        json=_pipeline_payload(trained_model_dir, text=source_text),
    )
    assert response.status_code == 200
    body = response.json()
    assert calls["count"] == 2
    assert body["retry_used"] is True
    assert body["attempts"] == 2
    assert body["style_consistent"] is False
    assert "ELM top1 为 施耐庵(95.0%)" in body["consistency_reason"]
    assert "非目标作者 吴承恩(5.0%)" in body["consistency_reason"]
    assert body["retry_feedback"] and "func.pronoun_k=" in body["retry_feedback"]
    _cleanup_radar(body)


def test_pipeline_sn_target_prob_high_but_top1_cao_must_fail(client, trained_model_dir, monkeypatch):
    """施耐庵场景：target_prob=0.335 高但 top1 曹雪芹 0.373，不得通过且触发定量重试。"""
    from backend.api import style_classifier as sc

    corpus_dir = trained_model_dir / "sn_corpus"
    corpus_dir.mkdir()
    (corpus_dir / "施耐庵.txt").write_text(
        "武松把那大虫顶花皮揪住，一按按将下来，提起铁锤般拳头只顾打。" * 20,
        encoding="utf-8",
    )
    monkeypatch.setattr(sc, "_default_corpus_dir", lambda: corpus_dir)

    source_text = "却说武松在景阳冈上，见那大虫扑来，只一闪，闪在大虫背后。"
    cao_version = "武松转身避开猛虎的扑击，心里暗暗吃惊，他心想自己若是失手便要葬身于此。"
    responses = [cao_version, cao_version]
    prompts: list[str] = []
    calls = {"count": 0}

    def transport(url, headers, payload, timeout):
        prompts.append(payload["messages"][0]["content"])
        content = responses[min(calls["count"], len(responses) - 1)]
        calls["count"] += 1
        return {"choices": [{"message": {"content": content}}]}

    client.app.state.llm_transport = SimpleNamespace(post_json=transport)

    def fake_predict_style(model, text, class_names=None):
        if text == source_text:
            return "施耐庵", 0, {"施耐庵": 0.9, "曹雪芹": 0.1}
        return "曹雪芹", 1, {"曹雪芹": 0.373, "施耐庵": 0.335, "吴承恩": 0.152, "罗贯中": 0.140}

    monkeypatch.setattr(sc, "_predict_style", fake_predict_style)
    response = client.post(
        "/api/classify/style-pipeline",
        json=_pipeline_payload(trained_model_dir, text=source_text),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["original_author"] == "施耐庵"
    assert calls["count"] == 2
    assert body["retry_used"] is True and body["attempts"] == 2
    assert body["style_consistent"] is False
    assert "ELM top1 为 曹雪芹(37.3%)" in body["consistency_reason"]
    assert "非目标作者 施耐庵(33.5%)" in body["consistency_reason"]
    assert body["generated_author"] == "曹雪芹"
    assert body["target_author_prob"] == pytest.approx(0.335)
    # 定量反馈针对施耐庵的可量化偏差维度并含短句/代词/分号指令
    feedback = body["retry_feedback"]
    assert feedback and "上一版被识别为 曹雪芹" in feedback
    assert "（目标≈" in feedback and "现代代词控制在约 14/千字" in feedback
    assert "长句占比不超过三成半" in feedback and "600-800 字" in feedback
    assert feedback in prompts[1]
    _cleanup_radar(body)


def test_pipeline_sn_retry_first_cao_then_sn(client, trained_model_dir, monkeypatch):
    """施耐庵第一次 top1 曹雪芹，重试后回到施耐庵：style_consistent=True。"""
    from backend.api import style_classifier as sc

    corpus_dir = trained_model_dir / "sn_corpus2"
    corpus_dir.mkdir()
    (corpus_dir / "施耐庵.txt").write_text(
        "武松把那大虫顶花皮揪住，一按按将下来，提起铁锤般拳头只顾打。" * 20,
        encoding="utf-8",
    )
    monkeypatch.setattr(sc, "_default_corpus_dir", lambda: corpus_dir)

    source_text = "却说武松在景阳冈上，见那大虫扑来，只一闪，闪在大虫背后。"
    cao_version = "武松转身避开猛虎的扑击，心里暗暗吃惊，他心想自己若是失手便要葬身于此。"
    sn_version = (
        "武松见那大虫扑来，只一闪，闪在大虫背后；大虫把前爪搭地，腰胯一掀，"
        "武松只一躲，躲在一边；大虫吼一声，把铁棒也似虎尾倒竖起来只一剪，"
        "武松却又闪在一边，轮起梢棒尽平生气力劈将下来。"
    )
    responses = [cao_version, sn_version]
    prompts: list[str] = []
    calls = {"count": 0}

    def transport(url, headers, payload, timeout):
        prompts.append(payload["messages"][0]["content"])
        content = responses[min(calls["count"], len(responses) - 1)]
        calls["count"] += 1
        return {"choices": [{"message": {"content": content}}]}

    client.app.state.llm_transport = SimpleNamespace(post_json=transport)

    def fake_predict_style(model, text, class_names=None):
        if text == source_text or text == sn_version:
            return "施耐庵", 0, {"施耐庵": 0.72, "曹雪芹": 0.14, "吴承恩": 0.08, "罗贯中": 0.06}
        return "曹雪芹", 1, {"曹雪芹": 0.373, "施耐庵": 0.335, "吴承恩": 0.152, "罗贯中": 0.140}

    monkeypatch.setattr(sc, "_predict_style", fake_predict_style)
    response = client.post(
        "/api/classify/style-pipeline",
        json=_pipeline_payload(trained_model_dir, text=source_text),
    )
    assert response.status_code == 200
    body = response.json()
    assert calls["count"] == 2
    assert body["retry_used"] is True and body["attempts"] == 2
    assert body["generated_text"] == sn_version
    assert body["generated_author"] == "施耐庵"
    assert body["style_consistent"] is True
    assert "ELM top1 为目标作者 施耐庵(72.0%)" in body["consistency_reason"]
    assert body["retry_feedback"] and "曹雪芹" in body["retry_feedback"]
    assert body["retry_feedback"] in prompts[1]
    _cleanup_radar(body)


def test_pipeline_no_retry_when_author_matches(client, trained_model_dir, monkeypatch):
    from backend.api import style_classifier as sc

    monkeypatch.setattr(sc, "_default_corpus_dir", lambda: trained_model_dir / "nonexistent")
    calls = {"count": 0}

    def single_transport(url, headers, payload, timeout):
        calls["count"] += 1
        return {"choices": [{"message": {"content": "却说那将军勒马驻足，缓兵而退。"}}]}

    client.app.state.llm_transport = SimpleNamespace(post_json=single_transport)
    monkeypatch.setattr(
        sc,
        "_predict_style",
        lambda model, text, class_names=None: ("吴承恩", 0, {"吴承恩": 0.9, "施耐庵": 0.1}),
    )
    response = client.post(
        "/api/classify/style-pipeline",
        json=_pipeline_payload(trained_model_dir, text="却说群雄逐鹿。"),
    )
    assert response.status_code == 200
    body = response.json()
    assert calls["count"] == 1
    assert body["retry_used"] is False
    assert body["attempts"] == 1
    assert body["retry_feedback"] is None
    assert body["style_consistent"] is True
    assert body["target_author_prob"] == pytest.approx(0.9)
    _cleanup_radar(body)


def test_corpus_fallback_missing_author(client, trained_model_dir, monkeypatch):
    from backend.api import style_classifier as sc

    corpus_dir = trained_model_dir / "empty_corpus"
    corpus_dir.mkdir()
    monkeypatch.setattr(sc, "_default_corpus_dir", lambda: corpus_dir)
    assert sc._corpus_fallback("未知作者") == ""
    assert sc._corpus_fallback(None) == ""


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
