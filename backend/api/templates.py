"""模板管理路由。"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.api.deps import SessionDep
from backend.services.templates import service as template_service

router = APIRouter(prefix="/templates", tags=["templates"])


class TemplateIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    category: str
    content: str = ""
    description: str = ""
    sort_order: int = 0


class TemplatePatch(BaseModel):
    name: str | None = None
    category: str | None = None
    content: str | None = None
    description: str | None = None
    is_favorite: bool | None = None
    sort_order: int | None = None


def _serialize(template) -> dict:
    return {
        "id": template.id,
        "name": template.name,
        "category": template.category,
        "content": template.content,
        "description": template.description,
        "is_favorite": template.is_favorite,
        "sort_order": template.sort_order,
        "created_at": template.created_at.isoformat() if template.created_at else None,
        "updated_at": template.updated_at.isoformat() if template.updated_at else None,
    }


@router.get("")
def list_templates(category: str | None = None, session: Session = SessionDep) -> list[dict]:
    return [_serialize(t) for t in template_service.list_templates(session, category)]


@router.post("", status_code=201)
def create_template(payload: TemplateIn, session: Session = SessionDep) -> dict:
    try:
        template = template_service.create_template(
            session,
            name=payload.name,
            category=payload.category,
            content=payload.content,
            description=payload.description,
            sort_order=payload.sort_order,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _serialize(template)


@router.patch("/{template_id}")
def update_template(template_id: int, payload: TemplatePatch, session: Session = SessionDep) -> dict:
    changes = {k: v for k, v in payload.model_dump().items() if v is not None}
    try:
        template = template_service.update_template(session, template_id, **changes)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _serialize(template)


@router.delete("/{template_id}")
def delete_template(template_id: int, session: Session = SessionDep) -> dict:
    if not template_service.delete_template(session, template_id):
        raise HTTPException(status_code=404, detail="模板不存在。")
    return {"deleted": True}
