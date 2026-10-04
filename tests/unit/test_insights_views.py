"""桌面洞察视图测试：看板、章节摘要、角色关系图谱（离屏模式）。"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from desktop.ui.views.progress_dashboard import ProgressDashboardView  # noqa: E402
from desktop.ui.views.relation_graph_view import RelationGraphView  # noqa: E402
from desktop.ui.views.summary_view import SummaryView  # noqa: E402


class FakeClient:
    def __init__(self):
        self.extract_calls: list[tuple[int, dict]] = []
        self.summary_calls: list[tuple[int, dict]] = []
        self.chapter_updates: list[tuple[int, dict]] = []
        self._characters = [
            {"id": 1, "name": "甲", "aliases": ["阿甲"], "role": "protagonist", "profile": "守塔人"},
            {"id": 2, "name": "乙", "aliases": [], "role": "antagonist", "profile": "走私者"},
            {"id": 3, "name": "丙", "aliases": [], "role": "supporting", "profile": ""},
        ]
        self._relations = [
            {"id": 1, "source_id": 1, "source_name": "甲", "target_id": 2, "target_name": "乙",
             "kind": "rival", "description": "宿敌"},
            {"id": 2, "source_id": 1, "source_name": "甲", "target_id": 3, "target_name": "丙",
             "kind": "friend", "description": "旧识"},
        ]

    # ---- 基础 ----
    def list_projects(self):
        return [{"id": 7, "name": "图谱书", "summary": ""}]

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

    def project_overview(self, project_id):
        return {
            "id": project_id,
            "name": "图谱书",
            "chapters": [
                {"id": 11, "title": "第一章", "status": "drafting", "word_count": 120,
                 "version_count": 1, "synopsis": "旧梗概"},
            ],
            "characters": self._characters,
            "relations": self._relations,
        }

    def project_progress(self, project_id):
        return {
            "project": {"id": project_id, "name": "图谱书", "summary": ""},
            "chapter_count": 1,
            "status_counts": {"planned": 0, "drafting": 1, "revising": 0, "done": 0},
            "total_words": 120,
            "target_words": 1000,
            "word_progress": 0.12,
            "chapter_progress": 0.0,
            "recent_window_days": 7,
            "recent_versions": 2,
            "recent_words": 240,
            "chapters": [
                {"id": 11, "title": "第一章", "status": "drafting", "word_count": 120,
                 "target_words": 1000, "version_count": 1, "synopsis": ""},
            ],
        }

    # ---- 摘要 ----
    def summarize_chapter(self, chapter_id, payload):
        self.summary_calls.append((chapter_id, payload))
        return {
            "synopsis": "AI 生成的梗概。",
            "chunked": False,
            "chunk_count": 1,
            "budget_reports": [
                {"stage": "summary", "input_tokens": 42, "usable_tokens": 1000,
                 "status": "safe"}
            ],
        }

    def update_chapter(self, chapter_id, changes):
        self.chapter_updates.append((chapter_id, changes))
        return {"id": chapter_id}

    # ---- 关系抽取 ----
    def extract_relations(self, project_id, payload):
        self.extract_calls.append((project_id, payload))
        self._characters.append(
            {"id": 4, "name": "丁", "aliases": [], "role": "minor", "profile": ""}
        )
        self._relations.append(
            {"id": 3, "source_id": 2, "source_name": "乙", "target_id": 4, "target_name": "丁",
             "kind": "associated", "description": "同伙"}
        )
        return {
            "characters_created": 1,
            "characters_matched": 0,
            "relations_created": 1,
            "relations_skipped": 0,
            "chapters_used": [11],
            "chapters_dropped": [],
            "warnings": [],
        }


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_progress_dashboard_renders_report(qapp):
    view = ProgressDashboardView(FakeClient())
    assert view.project_combo.count() == 1
    assert view.table.rowCount() == 1
    assert view.table.item(0, 0).text() == "第一章"
    assert view.total_words_label.text().startswith("总字数：120")
    assert view.word_progress_bar.value() == 12
    assert view.status_bars["drafting"].value() == 1
    assert "2 个版本" in view.recent_label.text()
    view.deleteLater()


def test_summary_view_generate_and_save(qapp):
    client = FakeClient()
    view = SummaryView(client)
    assert view.chapter_combo.count() == 1
    assert view.synopsis_edit.toPlainText() == "旧梗概"  # 载入既有梗概

    view.provider_combo.setCurrentIndex(0)
    view.model_combo.setCurrentIndex(0)
    view.api_key_edit.setText("sk-test")
    view._on_generate()
    assert client.summary_calls == [(11, {
        "provider_id": "openai", "model_id": "gpt-4o", "api_key": "sk-test", "save": True,
    })]
    assert view.synopsis_edit.toPlainText() == "AI 生成的梗概。"
    assert "42 token" in view.status_label.text()

    view.synopsis_edit.setPlainText("人工修订的梗概。")
    view._on_save()
    assert client.chapter_updates == [(11, {"synopsis": "人工修订的梗概。"})]
    view.deleteLater()


def test_relation_graph_renders_nodes_and_edges(qapp):
    view = RelationGraphView(FakeClient())
    nodes = [item for item in view.scene.items() if item.__class__.__name__ == "_NodeItem"]
    assert len(nodes) == 3
    lines = [item for item in view.scene.items() if item.__class__.__name__ == "QGraphicsLineItem"]
    assert len(lines) == 2
    assert "3 个角色，2 条关系" in view.status_label.text()
    view.deleteLater()


def test_relation_graph_node_drag_updates_edges(qapp):
    view = RelationGraphView(FakeClient())
    nodes = [item for item in view.scene.items() if item.__class__.__name__ == "_NodeItem"]
    lines = [item for item in view.scene.items() if item.__class__.__name__ == "QGraphicsLineItem"]
    first = lines[0].line()
    nodes[0].setPos(nodes[0].pos().x() + 80, nodes[0].pos().y() + 40)
    moved = lines[0].line()
    assert (moved.x1(), moved.y1()) != (first.x1(), first.y1())
    view.deleteLater()


def test_relation_graph_extract_updates_scene(qapp):
    client = FakeClient()
    view = RelationGraphView(client)
    view.provider_combo.setCurrentIndex(0)
    view.model_combo.setCurrentIndex(0)
    view.api_key_edit.setText("sk-test")
    view._on_extract()
    assert len(client.extract_calls) == 1
    assert client.extract_calls[0][0] == 7
    nodes = [item for item in view.scene.items() if item.__class__.__name__ == "_NodeItem"]
    assert len(nodes) == 4
    assert "新增关系 1" in view.status_label.text()
    view.deleteLater()
