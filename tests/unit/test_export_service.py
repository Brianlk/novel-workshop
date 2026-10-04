"""导出服务测试：Markdown 拼装与 EPUB 结构。"""
from __future__ import annotations

import io
import zipfile

import pytest

from backend.db.entities import Chapter, DocumentVersion, Project
from backend.services.export import ExportError, ExportService, safe_filename


def _seed(session) -> int:
    project = Project(name="导出之书", summary="一个关于灯塔的故事。")
    session.add(project)
    session.flush()
    for index, (title, content) in enumerate(
        [("第一章 灯塔", "夜色降临。\n\n守塔人点亮了灯。"), ("第二章 归航", "船回来了。")]
    ):
        chapter = Chapter(project_id=project.id, title=title, order_index=index)
        session.add(chapter)
        session.flush()
        session.add(
            DocumentVersion(
                chapter_id=chapter.id, content=content, word_count=len(content), label="v1"
            )
        )
    session.flush()
    return project.id


def test_markdown_contains_project_and_chapters(session):
    project_id = _seed(session)
    content = ExportService().markdown(session, project_id)
    assert content.startswith("# 导出之书")
    assert "> 一个关于灯塔的故事。" in content
    assert "## 第一章 灯塔" in content
    assert "守塔人点亮了灯。" in content
    assert "## 第二章 归航" in content


def test_markdown_skips_empty_chapters(session):
    project = Project(name="有空章的书")
    session.add(project)
    session.flush()
    filled = Chapter(project_id=project.id, title="有正文", order_index=0)
    empty = Chapter(project_id=project.id, title="无正文", order_index=1)
    session.add_all([filled, empty])
    session.flush()
    session.add(
        DocumentVersion(chapter_id=filled.id, content="内容。", word_count=3, label="v1")
    )
    session.flush()
    content = ExportService().markdown(session, project.id)
    assert "有正文" in content
    assert "无正文" not in content


def test_markdown_errors(session):
    service = ExportService()
    with pytest.raises(ExportError):
        service.markdown(session, 999)
    project = Project(name="空书")
    session.add(project)
    session.flush()
    with pytest.raises(ExportError):
        service.markdown(session, project.id)


def test_epub_is_valid_container(session):
    project_id = _seed(session)
    data = ExportService().epub(session, project_id)
    assert data[:2] == b"PK"
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        names = bundle.namelist()
        assert "mimetype" in names
        # ebooklib 把 XHTML 放在 EPUB/ 目录下
        chapter_files = [n for n in names if "chap_" in n]
        assert len(chapter_files) == 2
        first = bundle.read(sorted(chapter_files)[0]).decode("utf-8")
        assert "灯塔" in first
        assert "守塔人点亮了灯。" in first
        assert "<p>" in first  # 段落已分页排版


def test_epub_errors(session):
    service = ExportService()
    with pytest.raises(ExportError):
        service.epub(session, 999)


def test_safe_filename():
    assert safe_filename("a/b:c") == "a b c"
    assert safe_filename('书名<>"|') == "书名"
    assert safe_filename("  ") == "导出"
