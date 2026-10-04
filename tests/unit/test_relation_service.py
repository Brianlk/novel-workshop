"""角色关系抽取服务测试：JSON 解析、合并入库、去重与预算截断。"""
from __future__ import annotations

import json

import pytest

from backend.db.entities import Chapter, Character, CharacterRelation, DocumentVersion, Project
from backend.services.projects.relations import (
    RelationExtractionError,
    RelationExtractionService,
    _parse_model_json,
)
from backend.settings import Settings


class FakeTransport:
    def __init__(self, outcome):
        self.outcome = outcome
        self.payloads = []

    def post_json(self, url, headers, payload, timeout):
        self.payloads.append(payload)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return {"choices": [{"message": {"content": self.outcome}}]}


def _make_project_with_chapters(session, contents: list[str]) -> Project:
    project = Project(name="图谱书")
    session.add(project)
    session.flush()
    for index, content in enumerate(contents, start=1):
        chapter = Chapter(project_id=project.id, title=f"第{index}章", order_index=index)
        session.add(chapter)
        session.flush()
        if content:
            session.add(
                DocumentVersion(chapter_id=chapter.id, content=content, word_count=len(content))
            )
    session.flush()
    return project


def _service(transport) -> RelationExtractionService:
    return RelationExtractionService(transport=transport)


def test_parse_model_json_strips_fences():
    raw = '```json\n{"characters": [], "relations": []}\n```'
    assert _parse_model_json(raw) == {"characters": [], "relations": []}
    assert _parse_model_json('前置说明 {"a": 1} 结尾') == {"a": 1}
    with pytest.raises(RelationExtractionError):
        _parse_model_json("完全没有 JSON")


def test_extract_creates_characters_and_relations(session):
    project = _make_project_with_chapters(session, ["甲与乙在海边争执。"])
    model_json = json.dumps(
        {
            "characters": [
                {"name": "甲", "aliases": ["阿甲"], "role": "protagonist", "profile": "灯塔守"},
                {"name": "乙", "role": "antagonist", "profile": "走私者"},
            ],
            "relations": [
                {"source": "甲", "target": "乙", "kind": "rival", "description": "宿敌"}
            ],
        },
        ensure_ascii=False,
    )
    outcome = _service(FakeTransport(model_json)).extract(
        session, project.id, "openai", "gpt-4o", "sk-test"
    )
    assert outcome.characters_created == 2
    assert outcome.relations_created == 1

    characters = session.query(Character).filter(Character.project_id == project.id).all()
    assert {c.name for c in characters} == {"甲", "乙"}
    relation = session.query(CharacterRelation).one()
    assert relation.kind == "rival"
    assert relation.source_id != relation.target_id


def test_extract_matches_existing_by_alias(session):
    project = _make_project_with_chapters(session, ["甲与乙同行。"])
    existing = Character(project_id=project.id, name="阿甲", aliases=json.dumps(["甲"], ensure_ascii=False))
    session.add(existing)
    session.flush()

    model_json = json.dumps(
        {
            "characters": [{"name": "甲"}],
            "relations": [],
        },
        ensure_ascii=False,
    )
    outcome = _service(FakeTransport(model_json)).extract(
        session, project.id, "openai", "gpt-4o", "sk-test"
    )
    assert outcome.characters_matched == 1
    assert outcome.characters_created == 0
    # 只有一个角色，不应重复建档
    assert session.query(Character).filter(Character.project_id == project.id).count() == 1


def test_extract_dedupes_relations(session):
    project = _make_project_with_chapters(session, ["甲与乙再次相遇。"])
    model_json = json.dumps(
        {
            "characters": [{"name": "甲"}, {"name": "乙"}],
            "relations": [
                {"source": "甲", "target": "乙", "kind": "friend"},
                {"source": "甲", "target": "乙", "kind": "friend"},
                {"source": "甲", "target": "甲", "kind": "friend"},
                {"source": "甲", "target": "路人丙", "kind": "friend"},
            ],
        },
        ensure_ascii=False,
    )
    outcome = _service(FakeTransport(model_json)).extract(
        session, project.id, "openai", "gpt-4o", "sk-test"
    )
    assert outcome.relations_created == 1
    assert outcome.relations_skipped == 3
    assert any("路人丙" in w for w in outcome.warnings)
    assert session.query(CharacterRelation).count() == 1


def test_extract_rejects_invalid_json(session):
    project = _make_project_with_chapters(session, ["正文。"])
    service = _service(FakeTransport("这不是 JSON"))
    with pytest.raises(RelationExtractionError, match="JSON"):
        service.extract(session, project.id, "openai", "gpt-4o", "sk-test")


def test_extract_errors(session):
    empty_project = _make_project_with_chapters(session, ["", ""])
    service = _service(FakeTransport("{}"))
    with pytest.raises(RelationExtractionError, match="项目不存在"):
        service.extract(session, 999, "openai", "gpt-4o", "sk-test")
    with pytest.raises(RelationExtractionError, match="正文"):
        service.extract(session, empty_project.id, "openai", "gpt-4o", "sk-test")

    project = _make_project_with_chapters(session, ["有正文。"])
    with pytest.raises(RelationExtractionError, match="不属于"):
        service.extract(session, project.id, "openai", "gpt-4o", "sk-test", chapter_ids=[999])


def test_extract_drops_chapters_when_over_budget(session):
    contents = [f"第{i}章内容，" + "情节文字。" * 40 for i in range(6)]
    project = _make_project_with_chapters(session, contents)
    small = Settings(default_context_window=2048, default_max_tokens=128, budget_safety_tokens=512)
    service = RelationExtractionService(
        transport=FakeTransport('{"characters": [], "relations": []}'), settings=small
    )
    outcome = service.extract(session, project.id, "openai", "gpt-test-small", "sk-test")
    assert outcome.chapters_used
    assert outcome.chapters_dropped
    assert len(outcome.chapters_used) + len(outcome.chapters_dropped) == 6
    assert any("跳过" in w for w in outcome.warnings)


def test_extract_filters_selected_chapters(session):
    project = _make_project_with_chapters(session, ["第一章正文。", "第二章正文。"])
    model_json = json.dumps(
        {"characters": [{"name": "甲"}], "relations": []}, ensure_ascii=False
    )
    outcome = _service(FakeTransport(model_json)).extract(
        session, project.id, "openai", "gpt-4o", "sk-test", chapter_ids=[1]
    )
    assert outcome.chapters_used == [1]
