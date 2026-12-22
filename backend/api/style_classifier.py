"""文风分类 API：单文本预测与完整风格生成链路。"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import SessionDep, TransportDep
from backend.db.entities import CorpusChunk, StyleFeature, StyleSignature
from backend.ml.artifacts import ArtifactStore
from backend.ml.elm import ELM
from backend.ml.features_vec import FEATURE_DIM, FEATURE_ORDER, vectorize
from backend.services.generation.llm.base import ChatClient, ChatMessage, CompletionRequest, LLMError
from backend.services.generation.prompt_builder import PromptBuilder, PromptSegment
from backend.services.style_engine.features import StyleAnalyzer
from backend.services.style_engine.retrieval import CandidateChunk, StyleRetriever
from backend.settings import PROVIDERS

router = APIRouter(prefix="/classify", tags=["style-classifier"])


class PredictRequest(BaseModel):
    text: str
    artifacts_dir: str | None = None
    name: str = "style_elm"


class PipelineRequest(BaseModel):
    text: str
    provider_id: str
    model: str
    api_key: str
    corpus_id: int | None = None
    reference_texts: list[str] = Field(default_factory=list)
    artifacts_dir: str | None = None
    name: str = "style_elm"
    max_tokens: int = 0
    temperature: float | None = None
    top_p: float | None = None


@lru_cache(maxsize=8)
def _load_model(artifacts_dir: str, name: str) -> ELM:
    """同一路径的模型只加载一次，避免重复 ELM.load。"""
    return ArtifactStore(artifacts_dir).load_model(name)


def _get_model(artifacts_dir: str | None, name: str) -> ELM:
    directory = str(artifacts_dir or ArtifactStore().base_dir)
    try:
        return _load_model(directory, name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="文风分类模型未训练，请先运行训练脚本") from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=f"文风分类模型不可用：{exc}") from exc


def _predict_style(model: ELM, text: str) -> tuple[str, dict[str, float]]:
    vector = vectorize(text).reshape(1, FEATURE_DIM)
    label = int(model.predict(vector)[0])
    probabilities = model.predict_proba(vector)[0]
    classes = model.classes_ if model.classes_ is not None else []
    distribution = {
        str(author): round(float(score), 6) for author, score in zip(classes, probabilities)
    }
    return str(label), distribution


def _retrieve_similar(
    session: Session, text: str, corpus_id: int | None, reference_texts: list[str], limit: int = 3
) -> list[str]:
    results = list(reference_texts)
    if corpus_id is not None:
        chunks = session.scalars(select(CorpusChunk).where(CorpusChunk.corpus_id == corpus_id)).all()
        candidates: list[CandidateChunk] = []
        for chunk in chunks:
            feature = session.get(StyleFeature, chunk.id)
            signature = session.get(StyleSignature, chunk.id)
            if feature is None or signature is None:
                continue
            candidates.append(
                CandidateChunk(
                    chunk_id=chunk.id,
                    content=chunk.content,
                    scene=chunk.scene,
                    metrics=json.loads(feature.metrics_json or "{}"),
                    sketch=tuple(json.loads(signature.sketch_json or "[]")),
                    is_enabled=chunk.is_enabled,
                )
            )
        if candidates:
            retriever = StyleRetriever(result_count=limit)
            results.extend(
                item.content
                for item in retriever.retrieve(text, candidates, query_metrics=StyleAnalyzer().analyze(text))
            )
    return results[:limit]


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "feature_dim": FEATURE_DIM, "feature_order": list(FEATURE_ORDER)}


@router.post("/predict")
def predict(request: PredictRequest) -> dict:
    text = (request.text or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="文本不能为空")
    model = _get_model(request.artifacts_dir, request.name)
    author, distribution = _predict_style(model, text)
    return {"author": author, "probabilities": distribution, "feature_dim": FEATURE_DIM}


@router.post("/style-pipeline")
def style_pipeline(
    request: PipelineRequest,
    session: Session = SessionDep,
    transport: Any = TransportDep,
) -> dict:
    text = (request.text or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="文本不能为空")
    if request.provider_id not in PROVIDERS:
        raise HTTPException(status_code=422, detail=f"未注册的 provider_id：{request.provider_id}")
    if not request.api_key or not request.api_key.strip():
        raise HTTPException(status_code=422, detail="API Key 不能为空")

    model = _get_model(request.artifacts_dir, request.name)
    author, distribution = _predict_style(model, text)
    references = _retrieve_similar(session, text, request.corpus_id, request.reference_texts)

    segments = [
        PromptSegment(
            kind="system_prefix",
            content=f"你是中文写作助手，请模仿下列文风创作：识别到的作者风格为 {author}。",
        ),
        PromptSegment(
            kind="example",
            content="\n\n".join(references),
            title="【参考片段】",
            droppable=True,
        ),
        PromptSegment(
            kind="constraint",
            content="只输出正文，不要解释；保留原文事实与逻辑。",
        ),
    ]
    built = PromptBuilder(segments).build()
    client = ChatClient(request.provider_id, request.api_key, transport=transport)
    completion = CompletionRequest(
        messages=[ChatMessage(role="user", content=built.text)],
        model=request.model,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
    )
    try:
        result = client.complete(completion)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=f"LLM 调用失败：{exc}") from exc
    if not result.text or not result.text.strip():
        raise HTTPException(status_code=502, detail="LLM 返回正文为空，请检查模型或服务商响应")

    generated_author, generated_distribution = _predict_style(model, result.text)
    radar_image: str | None = None
    radar_error: str | None = None
    try:
        from backend.viz.charts import default_report_dir, plot_style_radar

        store = ArtifactStore(request.artifacts_dir) if request.artifacts_dir else ArtifactStore()
        radar_image = str(
            plot_style_radar(
                vectorize(text),
                vectorize(result.text),
                default_report_dir(store) / f"{request.name}_pipeline_radar.png",
            )
        )
    except Exception as exc:  # 图表能力缺失不应使整条链路失败
        radar_error = str(exc)

    return {
        "author": author,
        "probabilities": distribution,
        "references": references,
        "prompt": built.text,
        "generated_text": result.text,
        "generated_author": generated_author,
        "generated_probabilities": generated_distribution,
        "radar_image": radar_image,
        "radar_error": radar_error,
    }
