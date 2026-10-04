"""桌面端冒烟测试：离屏模式构造主窗口与各视图。"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from desktop.core.backend_bridge import find_free_port  # noqa: E402
from desktop.ui.corpus_view import CorpusView  # noqa: E402
from desktop.ui.editor_view import EditorView  # noqa: E402
from desktop.ui.main_window import MainWindow  # noqa: E402
from desktop.ui.templates_view import TemplatesView  # noqa: E402
from desktop.ui.views import ExportView, VersionCompareView  # noqa: E402
from desktop.ui.workbench import WorkbenchView  # noqa: E402


class FakeClient:
    """覆盖视图构造期所需方法的假客户端。"""

    def list_projects(self):
        return [{"id": 1, "name": "示例作品", "summary": ""}]

    def project_overview(self, project_id):
        return {
            "id": project_id,
            "name": "示例作品",
            "chapters": [
                {"id": 11, "title": "第一章", "status": "drafting", "word_count": 120, "version_count": 1}
            ],
            "characters": [],
            "relations": [],
        }

    def list_providers(self):
        return [
            {
                "id": "openai",
                "name": "OpenAI",
                "models": [
                    {"id": "gpt-4o", "name": "GPT-4o"},
                    {"id": "gpt-4o-mini", "name": "GPT-4o Mini"},
                ],
            }
        ]

    def list_categories(self):
        return [
            {"id": "character", "name": "人物设定"},
            {"id": "background", "name": "背景设定"},
            {"id": "plot", "name": "剧情设定"},
            {"id": "example", "name": "范例文章"},
            {"id": "constraint", "name": "更多约束"},
        ]

    def list_templates(self, category=None):
        return [
            {"id": 1, "name": "主角", "category": "character", "content": "设定。", "description": ""}
        ]

    def list_corpora(self):
        return [{"id": 5, "name": "文风库", "chunk_count": 10, "total_chars": 8000, "index_status": "indexed"}]

    def list_versions(self, chapter_id):
        return [
            {"id": 91, "source": "manual", "label": "v1", "word_count": 5},
            {"id": 92, "source": "manual", "label": "v2", "word_count": 6},
        ]

    def get_version(self, chapter_id, version_id):
        return {"id": version_id, "source": "manual", "label": "v1", "content": "正文内容。"}

    def diff_versions(self, chapter_id, left_id, right_id):
        return {
            "left": {"id": left_id, "label": "v1"},
            "right": {"id": right_id, "label": "v2"},
            "hunks": [
                {"kind": "equal", "old_text": "相同段落。", "new_text": "相同段落。", "segments": []},
                {
                    "kind": "replace",
                    "old_text": "旧句子。",
                    "new_text": "新句子。",
                    "segments": [
                        {"kind": "equal", "text": ""},
                        {"kind": "delete", "text": "旧"},
                        {"kind": "insert", "text": "新"},
                        {"kind": "equal", "text": "句子。"},
                    ],
                },
            ],
        }

    def export_markdown(self, project_id):
        return {"filename": "示例作品.md", "content": "# 示例作品\n\n正文。"}

    def export_epub(self, project_id):
        return b"PK\x03\x04mock-epub"

    def create_chapter(self, payload):
        return {"id": 12, "title": payload["title"]}

    def project_progress(self, project_id):
        return {
            "project": {"id": project_id, "name": "示例作品", "summary": ""},
            "chapter_count": 1,
            "status_counts": {"planned": 0, "drafting": 1, "revising": 0, "done": 0},
            "total_words": 120,
            "target_words": 1000,
            "word_progress": 0.12,
            "chapter_progress": 0.0,
            "recent_window_days": 7,
            "recent_versions": 1,
            "recent_words": 120,
            "chapters": [
                {
                    "id": 11,
                    "title": "第一章",
                    "status": "drafting",
                    "word_count": 120,
                    "target_words": 1000,
                    "version_count": 1,
                    "synopsis": "",
                }
            ],
        }


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_find_free_port_returns_bindable(qapp):
    port = find_free_port()
    assert 1024 <= port <= 65535
    # 立即再取一个应不冲突
    assert find_free_port() != port


def test_main_window_constructs(qapp):
    window = MainWindow(FakeClient())
    assert window.tabs.count() == 9
    labels = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert labels == [
        "工作台", "章节编辑", "进度看板", "章节摘要", "角色图谱", "版本对比", "导出", "模板管理", "文风语料"
    ]
    # 项目树包含示例项目与章节
    assert window.tree.topLevelItemCount() == 1
    assert window.tree.topLevelItem(0).childCount() == 1
    window.deleteLater()


def test_workbench_populates_providers_and_templates(qapp):
    view = WorkbenchView(FakeClient())
    assert view.provider_combo.count() == 1
    assert view.model_combo.count() == 2
    assert view.template_list.count() == 1
    assert view.corpus_combo.count() == 2  # 占位 + 1 个语料库
    view.deleteLater()


def test_templates_view_loads_list(qapp):
    view = TemplatesView(FakeClient())
    assert view.template_list.count() == 1
    assert view.name_edit.text() == "主角"
    view.deleteLater()


def test_corpus_view_lists_corpora(qapp):
    view = CorpusView(FakeClient())
    assert view.corpus_list.count() == 1
    assert "文风库" in view.corpus_list.item(0).text()
    view.deleteLater()


def test_editor_view_loads_chapter_versions(qapp):
    view = EditorView(FakeClient())
    view.load_chapter({"id": 11, "title": "第一章", "status": "drafting"})
    assert view.version_combo.count() == 2
    assert view.content_edit.toPlainText() == "正文内容。"
    view.deleteLater()


def test_version_compare_view_renders_hunks(qapp):
    view = VersionCompareView(FakeClient())
    assert view.project_combo.count() == 1
    assert view.chapter_combo.count() == 1
    assert view.left_combo.count() == 2  # 两个版本，默认对比最近两个
    assert view.right_combo.currentData() == 92
    view._on_compare()
    assert "相同段落。" in view.diff_view.old_edit.toPlainText()
    assert "新句子。" in view.diff_view.new_edit.toPlainText()
    assert "修改 1 段" in view.status_label.text()
    view.deleteLater()


def test_export_view_lists_projects(qapp):
    view = ExportView(FakeClient())
    assert view.project_combo.count() == 1
    assert view.project_combo.currentText() == "示例作品"
    view.deleteLater()
