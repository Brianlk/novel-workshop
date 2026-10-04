"""项目导出服务：按章节顺序拼装当前版本正文，输出 Markdown 与 EPUB。"""
from __future__ import annotations

import html
import io
import re

from sqlalchemy.orm import Session

from backend.db.entities import Chapter, Project

# EPUB 正文排版：中文小说常用样式（首行缩进两字、居中标题）
EPUB_CSS = """
body { font-family: serif; line-height: 1.8; margin: 1em; }
h1 { text-align: center; font-size: 1.4em; margin: 1.5em 0 1em; }
p { text-indent: 2em; margin: 0.6em 0; }
"""

_INVALID_FILENAME = re.compile(r'[\\/:*?"<>|\r\n\t]')


class ExportError(Exception):
    """导出业务错误（项目不存在、无可导出正文等）。"""


def safe_filename(name: str) -> str:
    """去掉 Windows 文件名非法字符，压缩空白。"""
    cleaned = _INVALID_FILENAME.sub(" ", name).strip()
    return cleaned or "导出"


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.replace("\r\n", "\n").split("\n") if p.strip()]


def _chapter_content(chapter: Chapter) -> str:
    version = chapter.current_version
    return (version.content or "") if version is not None else ""


def _collect_chapters_with_content(project: Project) -> list[Chapter]:
    return [c for c in project.chapters if _chapter_content(c).strip()]


class ExportService:
    """把项目的章节当前版本导出为 Markdown 或 EPUB。"""

    def markdown(self, session: Session, project_id: int) -> str:
        """导出 Markdown：项目名为一级标题，章节为二级标题。"""
        project = self._get_project(session, project_id)
        chapters = _collect_chapters_with_content(project)
        if not chapters:
            raise ExportError("项目没有任何可导出的章节正文。")
        parts: list[str] = [f"# {project.name}"]
        if project.summary.strip():
            parts.append(f"> {project.summary.strip()}")
        for chapter in chapters:
            parts.append(f"## {chapter.title}")
            parts.append(_chapter_content(chapter).strip())
        return "\n\n".join(parts) + "\n"

    def epub(self, session: Session, project_id: int) -> bytes:
        """导出 EPUB 3：带目录与中文排版样式。"""
        try:
            from ebooklib import epub
        except ImportError as exc:  # pragma: no cover - 依赖缺失时的友好提示
            raise ExportError("缺少依赖 ebooklib，请先安装：pip install ebooklib") from exc

        project = self._get_project(session, project_id)
        chapters = _collect_chapters_with_content(project)
        if not chapters:
            raise ExportError("项目没有任何可导出的章节正文。")

        book = epub.EpubBook()
        book.set_identifier(f"flora-project-{project.id}")
        book.set_title(project.name)
        book.set_language("zh")
        book.add_author("Flora Editor")

        css = epub.EpubHtml(title="样式", file_name="style/main.css")
        css.content = EPUB_CSS
        book.add_item(css)

        items: list[epub.EpubHtml] = []
        for index, chapter in enumerate(chapters, start=1):
            item = epub.EpubHtml(
                title=chapter.title, file_name=f"chap_{index:04d}.xhtml", lang="zh"
            )
            paragraphs = _split_paragraphs(_chapter_content(chapter))
            body = "".join(f"<p>{html.escape(p)}</p>" for p in paragraphs)
            item.content = (
                "<html><head></head><body>"
                f"<h1>{html.escape(chapter.title)}</h1>{body}"
                "</body></html>"
            )
            item.add_item(css)
            book.add_item(item)
            items.append(item)

        book.toc = items
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())
        book.spine = ["nav", *items]

        buffer = io.BytesIO()
        epub.write_epub(buffer, book)
        return buffer.getvalue()

    def _get_project(self, session: Session, project_id: int) -> Project:
        project = session.get(Project, project_id)
        if project is None:
            raise ExportError("项目不存在。")
        return project
