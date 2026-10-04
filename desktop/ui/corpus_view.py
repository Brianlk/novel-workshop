"""文风语料视图：语料库管理、导入、索引与检索预览。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from desktop.core.api_client import ApiClient, ApiError

_STATUS_LABELS = {
    "empty": "未导入",
    "imported": "已导入未索引",
    "indexed": "可检索",
}


class CorpusView(QWidget):
    def __init__(self, client: ApiClient, parent=None):
        super().__init__(parent)
        self._client = client
        self._corpora: list[dict] = []
        self._build_ui()
        self.reload()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal, self)
        layout.addWidget(splitter)

        # 左：语料库列表与操作
        left = QWidget(splitter)
        left_layout = QVBoxLayout(left)
        self.corpus_list = QListWidget()
        self.corpus_list.currentRowChanged.connect(self._on_select)
        left_layout.addWidget(self.corpus_list)

        create_box = QGroupBox("新建语料库")
        create_form = QFormLayout(create_box)
        self.name_edit = QLineEdit()
        self.description_edit = QLineEdit()
        create_button = QPushButton("创建")
        create_button.clicked.connect(self._on_create)
        create_form.addRow("名称", self.name_edit)
        create_form.addRow("说明", self.description_edit)
        create_form.addRow(create_button)
        left_layout.addWidget(create_box)

        actions_row = QHBoxLayout()
        self.upload_button = QPushButton("导入文档…")
        self.index_button = QPushButton("重建索引")
        self.delete_button = QPushButton("删除语料库")
        self.upload_button.clicked.connect(self._on_upload)
        self.index_button.clicked.connect(self._on_index)
        self.delete_button.clicked.connect(self._on_delete)
        for button in (self.upload_button, self.index_button, self.delete_button):
            actions_row.addWidget(button)
        actions = QWidget()
        actions.setLayout(actions_row)
        left_layout.addWidget(actions)

        self.info_label = QLabel("")

        # 右：检索预览
        preview_box = QGroupBox("检索预览", splitter)
        preview_layout = QVBoxLayout(preview_box)
        self.query_edit = QPlainTextEdit()
        self.query_edit.setPlaceholderText("输入一段当前写作的文本，测试文风片段检索…")
        retrieve_button = QPushButton("检索")
        retrieve_button.clicked.connect(self._on_retrieve)
        self.result_list = QListWidget()
        self.result_status = QLabel("")
        preview_layout.addWidget(self.query_edit)
        preview_layout.addWidget(retrieve_button)
        preview_layout.addWidget(self.result_status)
        preview_layout.addWidget(self.result_list)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)

    def reload(self) -> None:
        try:
            self._corpora = self._client.list_corpora()
        except ApiError as exc:
            self.info_label.setText(str(exc))
            return
        self.corpus_list.clear()
        for corpus in self._corpora:
            status = _STATUS_LABELS.get(corpus["index_status"], corpus["index_status"])
            self.corpus_list.addItem(
                f"{corpus['name']}（{corpus['chunk_count']} 片段 · {status}）"
            )
        if self._corpora:
            self.corpus_list.setCurrentRow(0)

    def _selected_corpus_id(self) -> int | None:
        row = self.corpus_list.currentRow()
        if 0 <= row < len(self._corpora):
            return self._corpora[row]["id"]
        return None

    def _on_select(self, row: int) -> None:
        if 0 <= row < len(self._corpora):
            corpus = self._corpora[row]
            self.info_label.setText(
                f"{corpus['name']}：{corpus['chunk_count']} 片段，约 {corpus['total_chars']} 字。"
            )

    def _on_create(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            self.info_label.setText("请填写语料库名称。")
            return
        try:
            self._client.create_corpus(name, self.description_edit.text())
        except ApiError as exc:
            self.info_label.setText(str(exc))
            return
        self.name_edit.clear()
        self.description_edit.clear()
        self.reload()

    def _on_upload(self) -> None:
        corpus_id = self._selected_corpus_id()
        if corpus_id is None:
            self.info_label.setText("请先选择语料库。")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "选择参考文档", "", "文本文档 (*.txt *.md *.docx *.doc)"
        )
        if not path:
            return
        try:
            result = self._client.upload_document(corpus_id, path)
        except ApiError as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        self.info_label.setText(
            f"已导入 {result['imported_chunks']} 个片段，共 {result['total_chars']} 字。"
        )
        self.reload()

    def _on_index(self) -> None:
        corpus_id = self._selected_corpus_id()
        if corpus_id is None:
            return
        try:
            result = self._client.index_corpus(corpus_id)
        except ApiError as exc:
            QMessageBox.warning(self, "索引失败", str(exc))
            return
        self.info_label.setText(f"索引完成：{result['indexed_chunks']} 个片段可检索。")
        self.reload()

    def _on_delete(self) -> None:
        corpus_id = self._selected_corpus_id()
        if corpus_id is None:
            return
        confirm = QMessageBox.question(self, "删除语料库", "确定删除该语料库及其全部片段吗？")
        if confirm != QMessageBox.StandardButton.Yes:
            return
        try:
            self._client.delete_corpus(corpus_id)
        except ApiError as exc:
            QMessageBox.warning(self, "删除失败", str(exc))
            return
        self.reload()

    def _on_retrieve(self) -> None:
        corpus_id = self._selected_corpus_id()
        query = self.query_edit.toPlainText().strip()
        if corpus_id is None or not query:
            self.result_status.setText("请选择语料库并输入检索文本。")
            return
        try:
            result = self._client.retrieve(corpus_id, query)
        except ApiError as exc:
            self.result_status.setText(str(exc))
            return
        self.result_list.clear()
        for item in result["results"]:
            reasons = "、".join(item.get("reasons", []))
            self.result_list.addItem(
                f"[{item['scene']}] 相似度 {item['style_score']:.2f}（{reasons}）\n{item['content'][:120]}…"
            )
        self.result_status.setText(f"命中 {len(result['results'])} 个片段。")
