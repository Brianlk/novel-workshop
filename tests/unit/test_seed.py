"""种子数据幂等性。"""
from __future__ import annotations

from sqlalchemy import func, select

from backend.db.entities import Chapter, Project, Template
from backend.db.seed import STARTER_PROJECT_NAME, seed_if_empty


def test_seed_creates_starter_data(session):
    assert seed_if_empty(session) is True

    project = session.scalar(select(Project).where(Project.name == STARTER_PROJECT_NAME))
    assert project is not None
    assert len(project.chapters) == 2
    assert len(project.characters) == 2
    assert len(project.relations) == 2
    assert session.scalar(select(func.count()).select_from(Template)) >= 6


def test_seed_is_idempotent(session):
    assert seed_if_empty(session) is True
    assert seed_if_empty(session) is False

    assert session.scalar(select(func.count()).select_from(Project)) == 1
    assert session.scalar(select(func.count()).select_from(Chapter)) == 2
