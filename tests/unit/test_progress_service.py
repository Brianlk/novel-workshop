"""看板统计服务测试：状态分布、字数进度、近期活动。"""
from __future__ import annotations

from datetime import timedelta

import pytest

from backend.db.base import utcnow
from backend.db.entities import Chapter, Character, DocumentVersion, Project
from backend.services.projects.progress import build_progress


def _make_project(session, name="长篇"):
    project = Project(name=name, summary="测试简介")
    session.add(project)
    session.flush()
    return project


def _add_chapter(session, project, title, status="planned", target=1000, content="", order=0):
    chapter = Chapter(
        project_id=project.id, title=title, order_index=order, status=status, target_words=target
    )
    session.add(chapter)
    session.flush()
    if content:
        session.add(
            DocumentVersion(chapter_id=chapter.id, content=content, word_count=len(content))
        )
        session.flush()
    return chapter


def test_progress_missing_project(session):
    with pytest.raises(LookupError):
        build_progress(session, 999)


def test_progress_empty_project(session):
    project = _make_project(session)
    report = build_progress(session, project.id)
    assert report["chapter_count"] == 0
    assert report["status_counts"]["planned"] == 0
    assert report["word_progress"] is None
    assert report["chapter_progress"] is None
    assert report["recent_versions"] == 0


def test_progress_counts_status_and_words(session):
    project = _make_project(session)
    _add_chapter(session, project, "第一章", status="done", target=100, content="甲" * 80, order=1)
    _add_chapter(session, project, "第二章", status="drafting", target=200, order=2)
    _add_chapter(session, project, "第三章", status="planned", target=300, order=3)

    report = build_progress(session, project.id)
    assert report["status_counts"] == {"planned": 1, "drafting": 1, "revising": 0, "done": 1}
    assert report["total_words"] == 80
    assert report["target_words"] == 600
    assert report["word_progress"] == round(80 / 600, 4)
    assert report["chapter_progress"] == round(1 / 3, 4)
    titles = [row["title"] for row in report["chapters"]]
    assert titles == ["第一章", "第二章", "第三章"]
    assert report["chapters"][0]["version_count"] == 1
    assert report["chapters"][1]["version_count"] == 0


def test_progress_uses_latest_version_words(session):
    project = _make_project(session)
    chapter = _add_chapter(session, project, "第一章", status="drafting", target=100, order=1)
    old = DocumentVersion(chapter_id=chapter.id, content="旧版", word_count=2)
    old.created_at = utcnow() - timedelta(days=1)
    new = DocumentVersion(chapter_id=chapter.id, content="更新后的正文", word_count=6)
    new.created_at = utcnow()
    session.add_all([old, new])
    session.flush()
    report = build_progress(session, project.id)
    assert report["total_words"] == 6


def test_progress_recent_window(session):
    project = _make_project(session)
    chapter = _add_chapter(session, project, "第一章", status="done", target=10, order=1)
    fresh = DocumentVersion(chapter_id=chapter.id, content="今天", word_count=2)
    fresh.created_at = utcnow()
    stale = DocumentVersion(chapter_id=chapter.id, content="很久以前", word_count=6)
    stale.created_at = utcnow() - timedelta(days=30)
    session.add_all([fresh, stale])
    session.flush()

    report = build_progress(session, project.id)
    assert report["recent_versions"] == 1
    assert report["recent_words"] == 2
    assert report["total_words"] == 2  # 最新版本是刚保存的短版本


def test_progress_isolated_between_projects(session):
    first = _make_project(session, name="甲书")
    second = _make_project(session, name="乙书")
    _add_chapter(session, first, "第一章", content="内容", order=1)
    report = build_progress(session, second.id)
    assert report["chapter_count"] == 0
    assert report["total_words"] == 0


def test_progress_ignores_characters(session):
    project = _make_project(session)
    session.add(Character(project_id=project.id, name="路人"))
    session.flush()
    report = build_progress(session, project.id)
    assert report["chapter_count"] == 0
