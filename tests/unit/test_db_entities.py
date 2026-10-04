"""ORM 实体：CRUD、级联删除与聚合属性。"""
from __future__ import annotations

import json

from sqlalchemy import select

from backend.db.entities import (
    AuthorProfile,
    Chapter,
    Character,
    CharacterRelation,
    Corpus,
    CorpusChunk,
    DocumentVersion,
    EmbeddingVector,
    GenerationRecord,
    GenerationStage,
    Project,
    StyleFeature,
    StyleSignature,
    Template,
)
from backend.db.entities.template import StyleCard


def _make_project(session) -> Project:
    project = Project(name="测试作品", summary="简介")
    session.add(project)
    session.flush()
    return project


def test_chapter_tree_and_version_chain(session):
    project = _make_project(session)
    parent = Chapter(project_id=project.id, title="上卷", order_index=1)
    session.add(parent)
    session.flush()
    child = Chapter(project_id=project.id, parent_id=parent.id, title="第一章", order_index=1)
    session.add(child)
    session.flush()

    for index, content in enumerate(("第一版正文", "第二版正文")):
        session.add(
            DocumentVersion(
                chapter_id=child.id,
                source="draft" if index == 0 else "manual",
                content=content,
                word_count=len(content),
            )
        )
    session.flush()

    assert child.parent_id == parent.id
    assert child.current_version.content == "第二版正文"
    assert child.word_count == len("第二版正文")


def test_delete_project_cascades(session):
    project = _make_project(session)
    chapter = Chapter(project_id=project.id, title="章节", order_index=1)
    session.add(chapter)
    session.flush()
    session.add(DocumentVersion(chapter_id=chapter.id, content="正文"))
    session.flush()

    session.delete(project)
    session.flush()

    assert session.scalars(select(Chapter)).all() == []
    assert session.scalars(select(DocumentVersion)).all() == []


def test_characters_and_relations(session):
    project = _make_project(session)
    alice = Character(project_id=project.id, name="甲", aliases=json.dumps(["阿甲"]))
    bob = Character(project_id=project.id, name="乙")
    session.add_all([alice, bob])
    session.flush()
    session.add(
        CharacterRelation(
            project_id=project.id,
            source_id=alice.id,
            target_id=bob.id,
            kind="rival",
            description="宿敌",
        )
    )
    session.flush()

    relations = session.scalars(select(CharacterRelation)).all()
    assert len(relations) == 1
    assert relations[0].source.name == "甲"


def test_corpus_chunk_children_cascade(session):
    corpus = Corpus(name="语料A")
    session.add(corpus)
    session.flush()
    chunk = CorpusChunk(
        corpus_id=corpus.id,
        content="片段正文",
        content_hash="hash",
        char_count=5,
        article_key="a1",
    )
    session.add(chunk)
    session.flush()
    session.add(StyleFeature(chunk_id=chunk.id, metrics_json="{}"))
    session.add(StyleSignature(chunk_id=chunk.id, sketch_json="[]"))
    session.add(EmbeddingVector(chunk_id=chunk.id, backend="local", dim=8))
    session.add(AuthorProfile(corpus_id=corpus.id))
    session.flush()

    session.delete(corpus)
    session.flush()

    for entity in (CorpusChunk, StyleFeature, StyleSignature, EmbeddingVector, AuthorProfile):
        assert session.scalars(select(entity)).all() == []


def test_generation_record_stages_and_final_content(session):
    record = GenerationRecord(title="记录", provider_id="deepseek", model_id="m")
    session.add(record)
    session.flush()
    session.add(GenerationStage(record_id=record.id, stage_order=0, stage_name="draft", content="初稿"))
    session.add(
        GenerationStage(record_id=record.id, stage_order=1, stage_name="naturalize", content="自然化稿")
    )
    session.add(
        GenerationStage(
            record_id=record.id, stage_order=2, stage_name="style_rewrite", status="failed", content=""
        )
    )
    session.flush()

    assert record.final_content == "自然化稿"
    assert record.stage_output("draft").content == "初稿"
    assert record.stage_output("style_rewrite").ok is False


def test_template_and_style_card(session):
    template = Template(name="模板", category="example", content="范文")
    session.add(template)
    session.flush()
    session.add(StyleCard(template_id=template.id, source_hash="abc", status="ready"))
    session.flush()

    assert template.style_card.source_hash == "abc"
    session.delete(template)
    session.flush()
    assert session.scalars(select(StyleCard)).all() == []
