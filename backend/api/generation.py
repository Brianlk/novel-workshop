"""文章生成路由：预算预检、执行管线、记录查询。"""
from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import SessionDep, TransportDep
from backend.db.entities import Corpus, CorpusChunk, GenerationRecord, GenerationStage, StyleFeature, StyleSignature, Template
from backend.services.generation.budget import BudgetPlanner
from backend.services.generation.pipeline import (
    GenerationOptions,
    GenerationPipeline,
    PipelineError,
    PromptSegment,
)
from backend.services.generation.llm.base import LLMError
from backend.services.style_engine.features import StyleAnalyzer
from backend.services.style_engine.retrieval import CandidateChunk, StyleRetriever

router = APIRouter(prefix="/generation", tags=["generation"])


class NaturalizeOptions(BaseModel):
    enabled: bool = False
    prompt: str = ""


class StyleRewriteOptions(BaseModel):
    enabled: bool = False
    corpus_id: int | None = None
    reference_texts: list[str] = Field(default_factory=list)


class GenerationRequest(BaseModel):
    provider_id: str
    model_id: str
    api_key: str
    template_ids: list[int] = Field(default_factory=list)
    custom_prefix: str = ""
    custom_suffix: str = ""
    previous_article: str = ""
    title: str = "未命名"
    project_id: int | None = None
    chapter_id: int | None = None
    thinking: bool = False
    effort: str = "high"
    max_tokens: int = 0
    temperature: float | None = None
    top_p: float | None = None
    naturalize: NaturalizeOptions = Field(default_factory=NaturalizeOptions)
    style_rewrite: StyleRewriteOptions = Field(default_factory=StyleRewriteOptions)


class BudgetPreviewRequest(BaseModel):
    provider_id: str
    model_id: str
    template_ids: list[int] = Field(default_factory=list)
    custom_prefix: str = ""
    custom_suffix: str = ""
    previous_article: str = ""
    max_tokens: int = 0
    naturalize: bool = False
    style_rewrite: bool = False


def _load_segments(session: Session, request: GenerationRequest | BudgetPreviewRequest) -> list[PromptSegment]:
    segments: list[PromptSegment] = []
    if request.custom_prefix.strip():
        segments.append(PromptSegment("system_prefix", request.custom_prefix.strip()))
    if request.template_ids:
        templates = session.scalars(
            select(Template).where(Template.id.in_(request.template_ids))
        ).all()
        found = {t.id: t for t in templates}
        missing = [tid for tid in request.template_ids if tid not in found]
        if missing:
            raise HTTPException(status_code=400, detail=f"模板不存在：{missing}")
        for template in templates:
            segments.append(PromptSegment(kind=template.category, content=template.content))
    if request.previous_article.strip():
        segments.append(PromptSegment("previous_article", request.previous_article.strip()))
    if request.custom_suffix.strip():
        segments.append(PromptSegment("suffix", request.custom_suffix.strip()))
    return segments


def _collect_style_references(
    session: Session, corpus_id: int, query_text: str, limit: int = 5
) -> list[str]:
    chunks = session.scalars(
        select(CorpusChunk).where(CorpusChunk.corpus_id == corpus_id)
    ).all()
    if not chunks:
        return []
    analyzer = StyleAnalyzer()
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
    retriever = StyleRetriever(result_count=limit)
    results = retriever.retrieve(
        query_text,
        candidates,
        query_metrics=analyzer.analyze(query_text),
    )
    return [r.content for r in results]


def _persist_record(
    session: Session, request: GenerationRequest, result, warnings: list[str]
) -> int:
    record = GenerationRecord(
        title=request.title,
        project_id=request.project_id,
        chapter_id=request.chapter_id,
        provider_id=request.provider_id,
        model_id=request.model_id,
        thinking_enabled=request.thinking,
        template_ids=request.template_ids,
        notes="\n".join(warnings),
    )
    session.add(record)
    session.flush()
    for order, (stage_name, stage) in enumerate(result.stages.items()):
        session.add(
            GenerationStage(
                record_id=record.id,
                stage_order=order,
                stage_name=stage_name,
                status=stage.status,
                error_message=stage.error,
                content=stage.content,
                prompt=stage.prompt,
                reasoning=stage.reasoning,
            )
        )
    session.flush()
    return record.id


@router.post("/preview-budget")
def preview_budget(payload: BudgetPreviewRequest, session: Session = SessionDep) -> dict:
    segments = _load_segments(session, payload)
    planner = BudgetPlanner()
    from backend.services.generation.prompt_builder import PromptBuilder

    built = PromptBuilder(segments).build()
    draft = planner.evaluate(
        "draft", built.text, payload.provider_id, payload.model_id, max_tokens=payload.max_tokens
    )
    reports = [draft]
    if payload.naturalize:
        # 自然化阶段输入 ≈ 指令 + 初稿（初稿长度以提示词规模近似）
        reports.append(
            planner.evaluate(
                "naturalize",
                built.text * 2,
                payload.provider_id,
                payload.model_id,
                max_tokens=payload.max_tokens,
            )
        )
    if payload.style_rewrite:
        # 风格改写阶段输入 ≈ 指令 + 参考片段 + 上一版
        reports.append(
            planner.evaluate(
                "style_rewrite",
                built.text * 2,
                payload.provider_id,
                payload.model_id,
                max_tokens=payload.max_tokens,
                extra_output_reserve=draft.input_tokens,
            )
        )
    return {
        "prompt_tokens": built.estimated_tokens,
        "trimmed": built.trimmed,
        "stages": [report.__dict__ for report in reports],
    }


@router.post("/run")
def run_generation(
    payload: GenerationRequest,
    session: Session = SessionDep,
    transport: Any = TransportDep,
) -> dict:
    references: list[str] = list(payload.style_rewrite.reference_texts)
    if payload.style_rewrite.enabled and payload.style_rewrite.corpus_id:
        corpus = session.get(Corpus, payload.style_rewrite.corpus_id)
        if corpus is None:
            raise HTTPException(status_code=404, detail="语料库不存在。")
        query = payload.previous_article.strip() or payload.custom_prefix.strip()
        if query:
            references.extend(_collect_style_references(session, payload.style_rewrite.corpus_id, query))
        else:
            # 无上下文时退化为取语料的前几个片段
            chunks = session.scalars(
                select(CorpusChunk)
                .where(CorpusChunk.corpus_id == payload.style_rewrite.corpus_id)
                .order_by(CorpusChunk.source_order)
                .limit(3)
            ).all()
            references.extend(c.content for c in chunks)

    options = GenerationOptions(
        provider_id=payload.provider_id,
        model_id=payload.model_id,
        api_key=payload.api_key,
        thinking=payload.thinking,
        effort=payload.effort,
        max_tokens=payload.max_tokens,
        temperature=payload.temperature,
        top_p=payload.top_p,
        naturalize=payload.naturalize.enabled,
        naturalize_prompt=payload.naturalize.prompt,
        style_rewrite=payload.style_rewrite.enabled,
        style_reference_texts=references,
    )
    segments = _load_segments(session, payload)
    if not segments:
        raise HTTPException(status_code=400, detail="请至少启用一个模板或填写前文。")
    if not payload.api_key.strip():
        raise HTTPException(status_code=422, detail="缺少该服务的访问密钥，请填写后再生成。")

    try:
        pipeline = GenerationPipeline(options, segments, transport=transport)
        result = pipeline.run()
    except (PipelineError, LLMError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    record_id = _persist_record(session, payload, result, result.warnings)
    return {
        "record_id": record_id,
        "final_text": result.final_text,
        "warnings": result.warnings,
        "stages": {
            name: {
                "status": stage.status,
                "content": stage.content,
                "reasoning": stage.reasoning,
                "error": stage.error,
            }
            for name, stage in result.stages.items()
        },
    }


@router.get("/records")
def list_records(session: Session = SessionDep, limit: int = 50) -> list[dict]:
    records = session.scalars(
        select(GenerationRecord).order_by(GenerationRecord.created_at.desc()).limit(limit)
    ).all()
    return [
        {
            "id": record.id,
            "title": record.title,
            "model_id": record.model_id,
            "created_at": record.created_at.isoformat() if record.created_at else None,
            "final_preview": (record.final_content or "")[:200],
        }
        for record in records
    ]


@router.get("/records/{record_id}")
def get_record(record_id: int, session: Session = SessionDep) -> dict:
    record = session.get(GenerationRecord, record_id)
    if record is None:
        raise HTTPException(status_code=404, detail="记录不存在。")
    return {
        "id": record.id,
        "title": record.title,
        "provider_id": record.provider_id,
        "model_id": record.model_id,
        "notes": record.notes,
        "created_at": record.created_at.isoformat() if record.created_at else None,
        "stages": [
            {
                "stage": stage.stage_name,
                "status": stage.status,
                "content": stage.content,
                "error": stage.error_message,
            }
            for stage in record.stages
        ],
        "final_text": record.final_content,
    }
