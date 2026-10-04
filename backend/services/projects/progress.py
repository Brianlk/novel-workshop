"""写作进度看板统计：章节状态分布、字数进度与近期写作活动。"""
from __future__ import annotations

from datetime import timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.db.base import utcnow
from backend.db.entities import Chapter, DocumentVersion, Project
from backend.db.entities.project import CHAPTER_STATUSES

# 「近期」统计窗口（天）
RECENT_WINDOW_DAYS = 7


def build_progress(session: Session, project_id: int) -> dict:
    """汇总一个项目的写作进度快照。

    - 字数口径：每章取最新版本的字数（与章节树展示一致）；
    - 近期活动：窗口期内保存的所有版本数与其字数之和（近似值，
      同一章多次保存会重复计入，用于反映活跃度而非净增量）。
    """
    project = session.get(Project, project_id)
    if project is None:
        raise LookupError("项目不存在。")

    chapters = list(project.chapters)
    status_counts: dict[str, int] = {status: 0 for status in CHAPTER_STATUSES}
    chapter_rows: list[dict] = []
    total_words = 0
    target_words = 0
    for chapter in chapters:
        status_counts[chapter.status] = status_counts.get(chapter.status, 0) + 1
        words = chapter.word_count
        total_words += words
        target_words += chapter.target_words
        chapter_rows.append(
            {
                "id": chapter.id,
                "title": chapter.title,
                "status": chapter.status,
                "word_count": words,
                "target_words": chapter.target_words,
                "version_count": len(chapter.versions),
                "synopsis": chapter.synopsis,
                "updated_at": chapter.updated_at.isoformat() if chapter.updated_at else None,
            }
        )

    cutoff = utcnow() - timedelta(days=RECENT_WINDOW_DAYS)
    recent_count, recent_words = session.execute(
        select(
            func.count(DocumentVersion.id),
            func.coalesce(func.sum(DocumentVersion.word_count), 0),
        )
        .join(Chapter, Chapter.id == DocumentVersion.chapter_id)
        .where(Chapter.project_id == project_id, DocumentVersion.created_at >= cutoff)
    ).one()

    chapter_count = len(chapters)
    done_count = status_counts["done"]
    return {
        "project": {
            "id": project.id,
            "name": project.name,
            "summary": project.summary,
        },
        "chapter_count": chapter_count,
        "status_counts": status_counts,
        "total_words": total_words,
        "target_words": target_words,
        "word_progress": round(total_words / target_words, 4) if target_words else None,
        "chapter_progress": round(done_count / chapter_count, 4) if chapter_count else None,
        "recent_window_days": RECENT_WINDOW_DAYS,
        "recent_versions": int(recent_count),
        "recent_words": int(recent_words),
        "chapters": chapter_rows,
    }
