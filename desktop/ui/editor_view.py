"""章节编辑器视图：版本列表、正文编辑与保存新版本。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from desktop.core.api_client import ApiClient, ApiError


class EditorView(QWidget):
    def __init__(self, client: ApiClient, parent=None):
        super().__init__(parent)
        self._client = client
        self._chapter_id: int | None = None
        self._versions: list[dict] = []
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        top_row = QHBoxLayout()
        self.chapter_label = QLabel("请在左侧选择章节")
        self.version_combo = QComboBox()
        self.version_combo.currentIndexChanged.connect(self._on_version_selected)
        self.save_button = QPushButton("保存为新版本")
        self.save_button.clicked.connect(self._on_save)
        top_row.addWidget(self.chapter_label)
        top_row.addWidget(self.version_combo)
        top_row.addWidget(self.save_button)
        layout.addLayout(top_row)

        self.content_edit = QPlainTextEdit()
        self.content_edit.setPlaceholderText("章节正文……")
        layout.addWidget(self.content_edit)

        self.status_label = QLabel("")
        layout.addWidget(self.status_label)

    def load_chapter(self, chapter: dict) -> None:
        """由主窗口在章节树选择时调用。"""
        self._chapter_id = chapter["id"]
        self.chapter_label.setText(
            f"{chapter['title']}（{chapter.get('status', 'planned')}）"
        )
        try:
            self._versions = self._client.list_versions(chapter["id"])
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        self.version_combo.blockSignals(True)
        self.version_combo.clear()
        for version in self._versions:
            label = version.get("label") or version["source"]
            self.version_combo.addItem(label, userData=version["id"])
        self.version_combo.blockSignals(False)
        if self._versions:
            self.version_combo.setCurrentIndex(len(self._versions) - 1)
            self._load_version(self._versions[-1]["id"])
        else:
            self.content_edit.clear()

    def _on_version_selected(self, index: int) -> None:
        if not (0 <= index < len(self._versions)):
            return
        self._load_version(self._versions[index]["id"])

    def _load_version(self, version_id: int) -> None:
        if self._chapter_id is None:
            return
        try:
            version = self._client.get_version(self._chapter_id, version_id)
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        self.content_edit.setPlainText(version["content"])

    def _on_save(self) -> None:
        if self._chapter_id is None:
            self.status_label.setText("请先在左侧选择章节。")
            return
        content = self.content_edit.toPlainText()
        try:
            result = self._client.save_version(self._chapter_id, content)
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        self.status_label.setText(f"已保存（{result['word_count']} 字）。")
        self.load_chapter({"id": self._chapter_id, "title": self.chapter_label.text(), "status": ""})
