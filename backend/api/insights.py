"""写作洞察路由：进度看板、章节摘要、角色关系抽取。"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.api.deps import SessionDep, TransportDep
from backend.services.generation.llm.base import LLMError
from backend.services.projects.progress import build_progress
from backend.services.projects.relations import RelationExtractionError, RelationExtractionService
from backend.services.projects.summary import ChapterSummaryService, SummaryError

router = APIRouter(prefix="/insights", tags=["insights"])


class LLMOptions(BaseModel):
    provider_id: str
    model_id: str
    api_key: str
    max_tokens: int = 0


class SummaryRequest(LLMOptions):
    save: bool = True
    max_chunk_tokens: int = 0


class ExtractRequest(LLMOptions):
    chapter_ids: list[int] = Field(default_factory=list)


@router.get("/projects/{project_id}/progress")
def project_progress(project_id: int, session: Any = SessionDep) -> dict:
    try:
        return build_progress(session, project_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="项目不存在。") from exc


@router.post("/chapters/{chapter_id}/summary")
def summarize_chapter(
    chapter_id: int, payload: SummaryRequest, session: Any = SessionDep, transport: Any = TransportDep
) -> dict:
    if not payload.api_key.strip():
        raise HTTPException(status_code=422, detail="缺少该服务的访问密钥，请填写后再生成。")
    service = ChapterSummaryService(transport=transport)
    try:
        result = service.summarize(
            session,
            chapter_id,
            payload.provider_id,
            payload.model_id,
            payload.api_key,
            max_tokens=payload.max_tokens,
            save=payload.save,
            max_chunk_tokens=payload.max_chunk_tokens,
        )
    except SummaryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "synopsis": result.synopsis,
        "chunked": result.chunked,
        "chunk_count": result.chunk_count,
        "budget_reports": result.budget_reports,
    }


@router.post("/projects/{project_id}/extract-relations")
def extract_relations(
    project_id: int,
    payload: ExtractRequest,
    session: Any = SessionDep,
    transport: Any = TransportDep,
) -> dict:
    if not payload.api_key.strip():
        raise HTTPException(status_code=422, detail="缺少该服务的访问密钥，请填写后再生成。")
    service = RelationExtractionService(transport=transport)
    try:
        outcome = service.extract(
            session,
            project_id,
            payload.provider_id,
            payload.model_id,
            payload.api_key,
            chapter_ids=payload.chapter_ids or None,
            max_tokens=payload.max_tokens,
        )
    except RelationExtractionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return outcome.as_dict()
