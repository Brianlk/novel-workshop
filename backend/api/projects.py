"""创作项目路由：项目、章节树、版本、角色与关系。"""
from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import SessionDep
from backend.db.entities import (
    Chapter,
    Character,
    CharacterRelation,
    DocumentVersion,
    Project,
)
from backend.db.entities.project import CHAPTER_STATUSES
from backend.services.style_engine.diff import diff_texts_rich

router = APIRouter(tags=["projects"])


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    summary: str = ""


class ChapterIn(BaseModel):
    project_id: int
    parent_id: int | None = None
    title: str = Field(min_length=1, max_length=300)
    order_index: int = 0
    status: str = "planned"
    target_words: int = 0
    synopsis: str = ""


class ChapterPatch(BaseModel):
    title: str | None = None
    order_index: int | None = None
    status: str | None = None
    target_words: int | None = None
    synopsis: str | None = None


class VersionIn(BaseModel):
    content: str
    label: str = ""
    source: str = "manual"


class CharacterIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    aliases: list[str] = Field(default_factory=list)
    role: str = "supporting"
    profile: str = ""


class RelationIn(BaseModel):
    source_id: int
    target_id: int
    kind: str = "associated"
    description: str = ""


def _project_dict(project: Project) -> dict:
    return {
        "id": project.id,
        "name": project.name,
        "summary": project.summary,
        "created_at": project.created_at.isoformat() if project.created_at else None,
    }


def _chapter_dict(chapter: Chapter) -> dict:
    return {
        "id": chapter.id,
        "project_id": chapter.project_id,
        "parent_id": chapter.parent_id,
        "title": chapter.title,
        "order_index": chapter.order_index,
        "status": chapter.status,
        "target_words": chapter.target_words,
        "synopsis": chapter.synopsis,
        "word_count": chapter.word_count,
        "version_count": len(chapter.versions),
    }


# ---- 项目 ----


@router.get("/projects")
def list_projects(session: Session = SessionDep) -> list[dict]:
    return [_project_dict(p) for p in session.scalars(select(Project)).all()]


@router.post("/projects", status_code=201)
def create_project(payload: ProjectIn, session: Session = SessionDep) -> dict:
    project = Project(name=payload.name.strip(), summary=payload.summary)
    session.add(project)
    session.flush()
    return _project_dict(project)


@router.delete("/projects/{project_id}")
def delete_project(project_id: int, session: Session = SessionDep) -> dict:
    project = session.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="项目不存在。")
    session.delete(project)
    session.flush()
    return {"deleted": True}


@router.get("/projects/{project_id}/overview")
def project_overview(project_id: int, session: Session = SessionDep) -> dict:
    project = session.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="项目不存在。")
    characters = session.scalars(
        select(Character).where(Character.project_id == project_id)
    ).all()
    relations = session.scalars(
        select(CharacterRelation).where(CharacterRelation.project_id == project_id)
    ).all()
    name_by_id = {c.id: c.name for c in characters}
    return {
        **_project_dict(project),
        "chapters": [_chapter_dict(c) for c in project.chapters],
        "characters": [
            {
                "id": c.id,
                "name": c.name,
                "aliases": json.loads(c.aliases or "[]"),
                "role": c.role,
                "profile": c.profile,
            }
            for c in characters
        ],
        "relations": [
            {
                "id": r.id,
                "source_id": r.source_id,
                "source_name": name_by_id.get(r.source_id, "?"),
                "target_id": r.target_id,
                "target_name": name_by_id.get(r.target_id, "?"),
                "kind": r.kind,
                "description": r.description,
            }
            for r in relations
        ],
    }


# ---- 章节 ----


@router.post("/chapters", status_code=201)
def create_chapter(payload: ChapterIn, session: Session = SessionDep) -> dict:
    if session.get(Project, payload.project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在。")
    if payload.status not in CHAPTER_STATUSES:
        raise HTTPException(status_code=400, detail="未知的章节状态。")
    chapter = Chapter(
        project_id=payload.project_id,
        parent_id=payload.parent_id,
        title=payload.title.strip(),
        order_index=payload.order_index,
        status=payload.status,
        target_words=payload.target_words,
        synopsis=payload.synopsis,
    )
    session.add(chapter)
    session.flush()
    return _chapter_dict(chapter)


@router.patch("/chapters/{chapter_id}")
def update_chapter(chapter_id: int, payload: ChapterPatch, session: Session = SessionDep) -> dict:
    chapter = session.get(Chapter, chapter_id)
    if chapter is None:
        raise HTTPException(status_code=404, detail="章节不存在。")
    for field, value in payload.model_dump().items():
        if value is None:
            continue
        if field == "status" and value not in CHAPTER_STATUSES:
            raise HTTPException(status_code=400, detail="未知的章节状态。")
        setattr(chapter, field, value)
    session.flush()
    return _chapter_dict(chapter)


@router.delete("/chapters/{chapter_id}")
def delete_chapter(chapter_id: int, session: Session = SessionDep) -> dict:
    chapter = session.get(Chapter, chapter_id)
    if chapter is None:
        raise HTTPException(status_code=404, detail="章节不存在。")
    session.delete(chapter)
    session.flush()
    return {"deleted": True}


@router.get("/chapters/{chapter_id}/versions")
def list_versions(chapter_id: int, session: Session = SessionDep) -> list[dict]:
    chapter = session.get(Chapter, chapter_id)
    if chapter is None:
        raise HTTPException(status_code=404, detail="章节不存在。")
    return [
        {
            "id": v.id,
            "source": v.source,
            "label": v.label,
            "word_count": v.word_count,
            "created_at": v.created_at.isoformat() if v.created_at else None,
        }
        for v in chapter.versions
    ]


@router.get("/chapters/{chapter_id}/versions/{version_id}")
def get_version(chapter_id: int, version_id: int, session: Session = SessionDep) -> dict:
    version = session.get(DocumentVersion, version_id)
    if version is None or version.chapter_id != chapter_id:
        raise HTTPException(status_code=404, detail="版本不存在。")
    return {
        "id": version.id,
        "source": version.source,
        "label": version.label,
        "content": version.content,
        "word_count": version.word_count,
        "created_at": version.created_at.isoformat() if version.created_at else None,
    }


@router.post("/chapters/{chapter_id}/versions", status_code=201)
def save_version(chapter_id: int, payload: VersionIn, session: Session = SessionDep) -> dict:
    chapter = session.get(Chapter, chapter_id)
    if chapter is None:
        raise HTTPException(status_code=404, detail="章节不存在。")
    version = DocumentVersion(
        chapter_id=chapter_id,
        source=payload.source,
        label=payload.label,
        content=payload.content,
        word_count=len(payload.content),
    )
    session.add(version)
    session.flush()
    return {"id": version.id, "word_count": version.word_count}


def _version_brief(version: DocumentVersion) -> dict:
    return {
        "id": version.id,
        "source": version.source,
        "label": version.label,
        "word_count": version.word_count,
        "created_at": version.created_at.isoformat() if version.created_at else None,
    }


@router.get("/chapters/{chapter_id}/versions/{left_id}/diff/{right_id}")
def diff_versions(
    chapter_id: int, left_id: int, right_id: int, session: Session = SessionDep
) -> dict:
    """对比同一章节的两个版本：左为旧版，右为新版。"""
    left = session.get(DocumentVersion, left_id)
    right = session.get(DocumentVersion, right_id)
    for version in (left, right):
        if version is None or version.chapter_id != chapter_id:
            raise HTTPException(status_code=404, detail="版本不存在。")
    hunks = diff_texts_rich(left.content, right.content)
    return {
        "left": _version_brief(left),
        "right": _version_brief(right),
        "hunks": [
            {
                "kind": h.kind,
                "old_text": h.old_text,
                "new_text": h.new_text,
                "segments": [
                    {"kind": kind, "text": text} for kind, text in (h.segments or [])
                ],
            }
            for h in hunks
        ],
    }


# ---- 角色与关系 ----


@router.post("/projects/{project_id}/characters", status_code=201)
def create_character(project_id: int, payload: CharacterIn, session: Session = SessionDep) -> dict:
    if session.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在。")
    character = Character(
        project_id=project_id,
        name=payload.name.strip(),
        aliases=json.dumps(payload.aliases, ensure_ascii=False),
        role=payload.role,
        profile=payload.profile,
    )
    session.add(character)
    session.flush()
    return {"id": character.id, "name": character.name}


@router.delete("/characters/{character_id}")
def delete_character(character_id: int, session: Session = SessionDep) -> dict:
    character = session.get(Character, character_id)
    if character is None:
        raise HTTPException(status_code=404, detail="角色不存在。")
    session.delete(character)
    session.flush()
    return {"deleted": True}


@router.post("/projects/{project_id}/relations", status_code=201)
def create_relation(project_id: int, payload: RelationIn, session: Session = SessionDep) -> dict:
    if session.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="项目不存在。")
    relation = CharacterRelation(
        project_id=project_id,
        source_id=payload.source_id,
        target_id=payload.target_id,
        kind=payload.kind,
        description=payload.description,
    )
    session.add(relation)
    session.flush()
    return {"id": relation.id}
