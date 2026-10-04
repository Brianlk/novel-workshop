"""章节摘要服务测试：直接摘要、超预算分块、写回与错误路径。"""
from __future__ import annotations

import pytest

from backend.db.entities import Chapter, DocumentVersion, Project
from backend.services.generation.llm.base import LLMError
from backend.services.projects.summary import ChapterSummaryService, SummaryError, _split_by_tokens
from backend.settings import Settings


class FakeTransport:
    """按序返回结果；耗尽后返回兜底文案（分块场景调用次数不定）。"""

    def __init__(self, outcomes=()):
        self.outcomes = list(outcomes)
        self.payloads = []

    def post_json(self, url, headers, payload, timeout):
        self.payloads.append(payload)
        if self.outcomes:
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return {"choices": [{"message": {"content": outcome}}]}
        return {"choices": [{"message": {"content": "部分梗概。"}}]}


def _make_chapter(session, content="夜里起了南风，雾被吹散了一些。") -> Chapter:
    project = Project(name="摘要书")
    session.add(project)
    session.flush()
    chapter = Chapter(project_id=project.id, title="第一章", order_index=1, status="drafting")
    session.add(chapter)
    session.flush()
    if content:
        session.add(
            DocumentVersion(chapter_id=chapter.id, content=content, word_count=len(content))
        )
        session.flush()
    return chapter


def test_split_by_tokens_respects_limit():
    paragraphs = "\n".join(f"第{i}段。" + "内容" * 30 for i in range(10))
    chunks = _split_by_tokens(paragraphs, 200)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) < len(paragraphs)


def test_summarize_direct_and_save(session):
    chapter = _make_chapter(session)
    transport = FakeTransport(["灯塔下的重逢梗概。"])
    service = ChapterSummaryService(transport=transport)
    result = service.summarize(session, chapter.id, "openai", "gpt-4o", "sk-test")
    assert result.synopsis == "灯塔下的重逢梗概。"
    assert result.chunked is False
    assert result.chunk_count == 1
    assert result.budget_reports[0]["stage"] == "summary"
    assert chapter.synopsis == "灯塔下的重逢梗概。"
    assert len(transport.payloads) == 1


def test_summarize_without_save(session):
    chapter = _make_chapter(session)
    service = ChapterSummaryService(transport=FakeTransport(["梗概。"]))
    result = service.summarize(session, chapter.id, "openai", "gpt-4o", "sk-test", save=False)
    assert result.synopsis == "梗概。"
    assert chapter.synopsis == ""


def test_summarize_chunked_when_over_budget(session):
    long_text = "\n".join(f"第{i}段：" + "内容" * 25 for i in range(16))
    chapter = _make_chapter(session, content=long_text)
    transport = FakeTransport()
    # 小上下文：全文超预算，但单块输入放得下
    small = Settings(default_context_window=1280, default_max_tokens=128, budget_safety_tokens=512)
    service = ChapterSummaryService(transport=transport, settings=small)

    result = service.summarize(
        session, chapter.id, "openai", "gpt-test-small", "sk-test", max_chunk_tokens=200
    )
    assert result.chunked is True
    assert result.chunk_count >= 4
    # 分块摘要 + 一次合并
    assert len(transport.payloads) == result.chunk_count + 1
    stages = [report["stage"] for report in result.budget_reports]
    assert stages[0] == "summary"
    assert "summary_chunk_1" in stages
    assert "summary_merge" in stages
    assert chapter.synopsis == "部分梗概。"


def test_summarize_missing_chapter(session):
    _make_chapter(session)
    service = ChapterSummaryService(transport=FakeTransport())
    with pytest.raises(SummaryError, match="章节不存在"):
        service.summarize(session, 999, "openai", "gpt-4o", "sk-test")


def test_summarize_empty_content_rejected(session):
    chapter = _make_chapter(session, content="")
    service = ChapterSummaryService(transport=FakeTransport())
    with pytest.raises(SummaryError, match="正文"):
        service.summarize(session, chapter.id, "openai", "gpt-4o", "sk-test")


def test_summarize_llm_error_propagates(session):
    chapter = _make_chapter(session)
    service = ChapterSummaryService(transport=FakeTransport([LLMError("网络请求失败")]))
    with pytest.raises(LLMError):
        service.summarize(session, chapter.id, "openai", "gpt-4o", "sk-test")
