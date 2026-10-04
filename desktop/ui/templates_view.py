"""模板管理视图：列表 + 编辑表单 + 风格卡。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QWidget,
)
from PySide6.QtCore import Qt

from desktop.core.api_client import ApiClient, ApiError


class TemplatesView(QWidget):
    def __init__(self, client: ApiClient, parent=None):
        super().__init__(parent)
        self._client = client
        self._templates: list[dict] = []
        self._current_id: int | None = None
        self._build_ui()
        self.reload()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal, self)
        layout.addWidget(splitter)

        self.template_list = QListWidget(splitter)
        self.template_list.currentRowChanged.connect(self._on_select)

        form_box = QGroupBox("模板编辑", splitter)
        form = QFormLayout(form_box)
        self.name_edit = QLineEdit()
        self.category_combo = QComboBox()
        self.description_edit = QLineEdit()
        self.content_edit = QPlainTextEdit()
        self.content_edit.setPlaceholderText("模板内容（人物/背景/剧情/范文/约束）")

        self.new_button = QPushButton("新建")
        self.save_button = QPushButton("保存")
        self.delete_button = QPushButton("删除")
        self.card_button = QPushButton("生成风格卡（范例）")
        for button in (self.new_button, self.save_button, self.delete_button, self.card_button):
            button.clicked.connect(lambda checked, b=button: self._on_button(b.text()))

        buttons_row = QHBoxLayout()
        for button in (self.new_button, self.save_button, self.delete_button):
            buttons_row.addWidget(button)

        self.status_label = QLabel("")

        form.addRow("名称", self.name_edit)
        form.addRow("分类", self.category_combo)
        form.addRow("说明", self.description_edit)
        form.addRow("内容", self.content_edit)
        form.addRow(self.card_button)
        buttons = QWidget()
        buttons.setLayout(buttons_row)
        form.addRow(buttons)
        form.addRow(self.status_label)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

    def reload(self) -> None:
        try:
            categories = self._client.list_categories()
            self.category_combo.clear()
            for category in categories:
                self.category_combo.addItem(category["name"], userData=category["id"])
            self._templates = self._client.list_templates()
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        self.template_list.clear()
        for template in self._templates:
            self.template_list.addItem(f"[{template['category']}] {template['name']}")
        if self._templates:
            self.template_list.setCurrentRow(0)
        else:
            self._clear_form()

    def _clear_form(self) -> None:
        self._current_id = None
        self.name_edit.clear()
        self.description_edit.clear()
        self.content_edit.clear()

    def _on_select(self, row: int) -> None:
        if not (0 <= row < len(self._templates)):
            return
        template = self._templates[row]
        self._current_id = template["id"]
        self.name_edit.setText(template["name"])
        self.description_edit.setText(template.get("description", ""))
        self.content_edit.setPlainText(template["content"])
        index = self.category_combo.findData(template["category"])
        if index >= 0:
            self.category_combo.setCurrentIndex(index)

    def _on_button(self, text: str) -> None:
        try:
            if text == "新建":
                self._create_template()
            elif text == "保存":
                self._save_template()
            elif text == "删除":
                self._delete_template()
            elif text.startswith("生成风格卡"):
                self._make_style_card()
        except ApiError as exc:
            self.status_label.setText(str(exc))

    def _create_template(self) -> None:
        payload = {
            "name": self.name_edit.text().strip() or "未命名模板",
            "category": self.category_combo.currentData() or "constraint",
            "content": self.content_edit.toPlainText(),
            "description": self.description_edit.text(),
        }
        self._client.create_template(payload)
        self.status_label.setText("已新建。")
        self.reload()

    def _save_template(self) -> None:
        if self._current_id is None:
            self.status_label.setText("请先在左侧选择一个模板。")
            return
        changes = {
            "name": self.name_edit.text().strip(),
            "category": self.category_combo.currentData(),
            "content": self.content_edit.toPlainText(),
            "description": self.description_edit.text(),
        }
        self._client.update_template(self._current_id, changes)
        self.status_label.setText("已保存。")
        self.reload()

    def _delete_template(self) -> None:
        if self._current_id is None:
            return
        self._client.delete_template(self._current_id)
        self.status_label.setText("已删除。")
        self.reload()

    def _make_style_card(self) -> None:
        if self._current_id is None:
            self.status_label.setText("请先选择范例模板。")
            return
        card = self._client.analyze_style_card(self._current_id)
        summary = card.get("card", {})
        self.status_label.setText(
            "风格卡已生成：平均句长 {:.0f}，对白比例 {:.0%}。".format(
                summary.get("avg_sentence_len", 0),
                summary.get("dialogue_ratio", 0),
            )
        )
