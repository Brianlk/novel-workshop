"""版本对比视图：选章节与两个版本，双栏展示差异。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from desktop.core.api_client import ApiClient, ApiError
from desktop.ui.widgets.diff_view import DiffView


class VersionCompareView(QWidget):
    def __init__(self, client: ApiClient, parent=None):
        super().__init__(parent)
        self._client = client
        self._chapters: list[dict] = []
        self._versions: list[dict] = []
        self._build_ui()
        self.reload()

    # ---- 界面 ----
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        select_box = QGroupBox("选择版本")
        select_form = QFormLayout(select_box)
        self.project_combo = QComboBox()
        self.project_combo.currentIndexChanged.connect(self._on_project_changed)
        self.chapter_combo = QComboBox()
        self.chapter_combo.currentIndexChanged.connect(self._on_chapter_changed)
        self.left_combo = QComboBox()
        self.right_combo = QComboBox()
        select_form.addRow("项目：", self.project_combo)
        select_form.addRow("章节：", self.chapter_combo)
        select_form.addRow("旧版本：", self.left_combo)
        select_form.addRow("新版本：", self.right_combo)
        layout.addWidget(select_box)

        actions = QHBoxLayout()
        self.compare_button = QPushButton("对比")
        self.compare_button.clicked.connect(self._on_compare)
        actions.addWidget(self.compare_button)
        actions.addStretch(1)
        layout.addLayout(actions)

        self.diff_view = DiffView()
        layout.addWidget(self.diff_view, stretch=1)

        self.status_label = QLabel("")
        layout.addWidget(self.status_label)

    # ---- 数据 ----
    def reload(self) -> None:
        try:
            projects = self._client.list_projects()
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        for project in projects:
            self.project_combo.addItem(project["name"], userData=project["id"])
        self.project_combo.blockSignals(False)
        if projects:
            self._on_project_changed(0)

    def _on_project_changed(self, index: int) -> None:
        project_id = self.project_combo.itemData(index)
        self.chapter_combo.clear()
        self._chapters = []
        if project_id is None:
            return
        try:
            overview = self._client.project_overview(project_id)
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        for chapter in overview.get("chapters", []):
            self.chapter_combo.addItem(chapter["title"], userData=chapter["id"])
            self._chapters.append(chapter)

    def _on_chapter_changed(self, index: int) -> None:
        chapter_id = self.chapter_combo.itemData(index)
        self.left_combo.clear()
        self.right_combo.clear()
        self._versions = []
        self.diff_view.clear()
        if chapter_id is None:
            return
        try:
            self._versions = self._client.list_versions(chapter_id)
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        for combo in (self.left_combo, self.right_combo):
            for version in self._versions:
                label = version.get("label") or version["source"]
                combo.addItem(f"{label}（{version['word_count']} 字）", userData=version["id"])
        if len(self._versions) >= 2:
            # 默认对比最近两个版本
            self.left_combo.setCurrentIndex(len(self._versions) - 2)
            self.right_combo.setCurrentIndex(len(self._versions) - 1)
        elif self._versions:
            self.left_combo.setCurrentIndex(0)
            self.right_combo.setCurrentIndex(0)

    def _version_label(self, version_id: int | None) -> str:
        for version in self._versions:
            if version["id"] == version_id:
                return version.get("label") or version["source"]
        return str(version_id)

    # ---- 动作 ----
    def _on_compare(self) -> None:
        chapter_id = self.chapter_combo.currentData()
        left_id = self.left_combo.currentData()
        right_id = self.right_combo.currentData()
        if chapter_id is None or left_id is None or right_id is None:
            self.status_label.setText("请先选择章节和两个版本。")
            return
        if left_id == right_id:
            self.diff_view.clear()
            self.status_label.setText("两个版本相同。")
            return
        try:
            result = self._client.diff_versions(chapter_id, left_id, right_id)
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        self.diff_view.set_headers(
            self._version_label(left_id), self._version_label(right_id)
        )
        stats = self.diff_view.set_hunks(result.get("hunks", []))
        if sum(stats.values()) == 0:
            self.status_label.setText("两个版本内容完全一致。")
        else:
            self.status_label.setText(
                f"差异：修改 {stats['replace']} 段，新增 {stats['insert']} 段，删除 {stats['delete']} 段。"
            )
