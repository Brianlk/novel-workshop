"""导出路由：项目正文导出为 Markdown / EPUB。"""
from __future__ import annotations

from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.api.deps import SessionDep
from backend.db.entities import Project
from backend.services.export import ExportError, ExportService, safe_filename

router = APIRouter(prefix="/export", tags=["export"])


class MarkdownExport(BaseModel):
    filename: str
    content: str


def _project_name(session: Session, project_id: int) -> str:
    project = session.get(Project, project_id)
    if project is None:
        raise ExportError("项目不存在。")
    return project.name


@router.get("/projects/{project_id}/markdown", response_model=MarkdownExport)
def export_markdown(project_id: int, session: Session = SessionDep) -> dict:
    service = ExportService()
    try:
        content = service.markdown(session, project_id)
        name = _project_name(session, project_id)
    except ExportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"filename": f"{safe_filename(name)}.md", "content": content}


@router.get("/projects/{project_id}/epub")
def export_epub(project_id: int, session: Session = SessionDep) -> Response:
    service = ExportService()
    try:
        payload = service.epub(session, project_id)
        name = _project_name(session, project_id)
    except ExportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    filename = f"{safe_filename(name)}.epub"
    # 中文文件名按 RFC 5987 编码，避免 latin-1 响应头编码错误
    quoted = quote(filename)
    return Response(
        content=payload,
        media_type="application/epub+zip",
        headers={
            "Content-Disposition": f"attachment; filename=\"project-{project_id}.epub\"; filename*=UTF-8''{quoted}",
        },
    )
