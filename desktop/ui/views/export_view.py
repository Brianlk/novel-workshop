"""导出视图：把项目正文导出为 Markdown / EPUB 文件。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from desktop.core.api_client import ApiClient, ApiError


class ExportView(QWidget):
    def __init__(self, client: ApiClient, parent=None):
        super().__init__(parent)
        self._client = client
        self._build_ui()
        self.reload()

    # ---- 界面 ----
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        select_box = QGroupBox("导出项目")
        select_form = QFormLayout(select_box)
        self.project_combo = QComboBox()
        select_form.addRow("项目：", self.project_combo)
        layout.addWidget(select_box)

        actions = QHBoxLayout()
        self.markdown_button = QPushButton("导出 Markdown…")
        self.markdown_button.clicked.connect(self._on_export_markdown)
        self.epub_button = QPushButton("导出 EPUB…")
        self.epub_button.clicked.connect(self._on_export_epub)
        actions.addWidget(self.markdown_button)
        actions.addWidget(self.epub_button)
        actions.addStretch(1)
        layout.addLayout(actions)

        layout.addStretch(1)

        self.status_label = QLabel("")
        layout.addWidget(self.status_label)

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

    # ---- 动作 ----
    def _current_selection(self) -> tuple[int | None, str]:
        index = self.project_combo.currentIndex()
        if index < 0:
            self.status_label.setText("请先选择项目。")
            return None, ""
        return self.project_combo.itemData(index), self.project_combo.currentText()

    def _save_bytes(self, default_name: str, data: bytes, success_note: str) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "导出到", default_name)
        if not path:
            return
        try:
            with open(path, "wb") as handle:
                handle.write(data)
        except OSError as exc:
            self.status_label.setText(f"写入文件失败：{exc}")
            return
        self.status_label.setText(success_note)

    def _on_export_markdown(self) -> None:
        project_id, project_name = self._current_selection()
        if project_id is None:
            return
        self.markdown_button.setEnabled(False)
        try:
            result = self._client.export_markdown(project_id)
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        finally:
            self.markdown_button.setEnabled(True)
        filename = result.get("filename") or f"{project_name}.md"
        content = (result.get("content") or "").encode("utf-8")
        self._save_bytes(filename, content, f"已导出 Markdown（{len(content)} 字节）。")

    def _on_export_epub(self) -> None:
        project_id, project_name = self._current_selection()
        if project_id is None:
            return
        self.epub_button.setEnabled(False)
        try:
            data = self._client.export_epub(project_id)
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        finally:
            self.epub_button.setEnabled(True)
        self._save_bytes(f"{project_name}.epub", data, f"已导出 EPUB（{len(data)} 字节）。")
