"""主窗口：项目/章节侧栏 + 功能标签页。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QInputDialog,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from desktop.core.api_client import ApiClient, ApiError
from desktop.ui.corpus_view import CorpusView
from desktop.ui.editor_view import EditorView
from desktop.ui.templates_view import TemplatesView
from desktop.ui.views import (
    ExportView,
    ProgressDashboardView,
    RelationGraphView,
    SummaryView,
    VersionCompareView,
)
from desktop.ui.workbench import WorkbenchView


class MainWindow(QMainWindow):
    def __init__(self, client: ApiClient, parent=None):
        super().__init__(parent)
        self._client = client
        self._chapters: dict[int, dict] = {}
        self.setWindowTitle("雨生编辑器")
        self.resize(1280, 800)
        self._build_ui()
        self.reload_projects()

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Horizontal, self)
        self.setCentralWidget(splitter)

        # 左：项目/章节树
        sidebar = QWidget(splitter)
        sidebar_layout = QVBoxLayout(sidebar)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabel("项目 / 章节")
        self.tree.itemSelectionChanged.connect(self._on_tree_selection)
        new_chapter_button = QPushButton("新建章节…")
        new_chapter_button.clicked.connect(self._on_new_chapter)
        refresh_button = QPushButton("刷新")
        refresh_button.clicked.connect(self.reload_projects)
        sidebar_layout.addWidget(self.tree)
        sidebar_layout.addWidget(new_chapter_button)
        sidebar_layout.addWidget(refresh_button)

        # 右：功能页
        self.tabs = QTabWidget(splitter)
        self.workbench = WorkbenchView(self._client)
        self.templates_view = TemplatesView(self._client)
        self.corpus_view = CorpusView(self._client)
        self.editor_view = EditorView(self._client)
        self.progress_view = ProgressDashboardView(self._client)
        self.summary_view = SummaryView(self._client)
        self.graph_view = RelationGraphView(self._client)
        self.compare_view = VersionCompareView(self._client)
        self.export_view = ExportView(self._client)
        self.tabs.addTab(self.workbench, "工作台")
        self.tabs.addTab(self.editor_view, "章节编辑")
        self.tabs.addTab(self.progress_view, "进度看板")
        self.tabs.addTab(self.summary_view, "章节摘要")
        self.tabs.addTab(self.graph_view, "角色图谱")
        self.tabs.addTab(self.compare_view, "版本对比")
        self.tabs.addTab(self.export_view, "导出")
        self.tabs.addTab(self.templates_view, "模板管理")
        self.tabs.addTab(self.corpus_view, "文风语料")

        self.statusBar().showMessage("就绪")

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)

    # ---- 项目树 ----
    def reload_projects(self) -> None:
        try:
            projects = self._client.list_projects()
        except ApiError as exc:
            self.statusBar().showMessage(str(exc))
            return
        self.tree.clear()
        self._chapters.clear()
        for project in projects:
            try:
                overview = self._client.project_overview(project["id"])
            except ApiError:
                overview = {"chapters": []}
            project_item = QTreeWidgetItem(self.tree, [project["name"]])
            project_item.setData(0, Qt.UserRole, {"type": "project", "id": project["id"]})
            for chapter in overview.get("chapters", []):
                label = f"{chapter['title']}（{chapter.get('status', '')} · {chapter.get('word_count', 0)} 字）"
                chapter_item = QTreeWidgetItem(project_item, [label])
                chapter_item.setData(
                    0, Qt.UserRole, {"type": "chapter", "id": chapter["id"]}
                )
                self._chapters[chapter["id"]] = chapter
            project_item.setExpanded(True)
        self.statusBar().showMessage(f"已载入 {len(projects)} 个项目。")

    def _on_tree_selection(self) -> None:
        items = self.tree.selectedItems()
        if not items:
            return
        data = items[0].data(0, Qt.UserRole) or {}
        if data.get("type") == "chapter" and data["id"] in self._chapters:
            self.tabs.setCurrentWidget(self.editor_view)
            self.editor_view.load_chapter(self._chapters[data["id"]])

    def _on_new_chapter(self) -> None:
        items = self.tree.selectedItems()
        project_id = None
        if items:
            data = items[0].data(0, Qt.UserRole) or {}
            if data.get("type") == "project":
                project_id = data["id"]
        if project_id is None:
            self.statusBar().showMessage("请先在左侧选择一个项目。")
            return
        title, ok = QInputDialog.getText(self, "新建章节", "章节标题：")
        if not ok or not title.strip():
            return
        try:
            self._client.create_chapter(
                {"project_id": project_id, "title": title.strip(), "status": "planned"}
            )
        except ApiError as exc:
            QMessageBox.warning(self, "新建失败", str(exc))
            return
        self.reload_projects()
