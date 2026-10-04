"""工作台视图：生成配置、执行与各阶段结果展示。"""
from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QWidget,
)

from desktop.core.api_client import ApiClient, ApiError

_STAGE_LABELS = (
    ("draft", "初稿"),
    ("naturalize", "自然化"),
    ("style_rewrite", "文风改写"),
)


class GenerateWorker(QThread):
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, client: ApiClient, payload: dict, parent=None):
        super().__init__(parent)
        self._client = client
        self._payload = payload

    def run(self) -> None:
        try:
            self.finished_ok.emit(self._client.run_generation(self._payload))
        except ApiError as exc:
            self.failed.emit(str(exc))


class WorkbenchView(QWidget):
    def __init__(self, client: ApiClient, parent=None):
        super().__init__(parent)
        self._client = client
        self._worker = None
        self._providers: list[dict] = []
        self._build_ui()
        self.reload()

    # ---- 界面 ----
    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal, self)
        layout.addWidget(splitter)

        # 左：生成配置
        config_box = QGroupBox("生成配置", splitter)
        form = QFormLayout(config_box)

        self.provider_combo = QComboBox()
        self.model_combo = QComboBox()
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("本篇标题")
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("仅本次会话使用，不会保存")

        self.template_list = QListWidget()
        self.template_list.setToolTip("勾选本次要启用的模板")

        self.prefix_edit = QPlainTextEdit()
        self.prefix_edit.setPlaceholderText("自定义前缀（可空）")
        self.prefix_edit.setFixedHeight(56)
        self.suffix_edit = QPlainTextEdit()
        self.suffix_edit.setPlaceholderText("输出要求（可空）")
        self.suffix_edit.setFixedHeight(56)
        self.previous_edit = QPlainTextEdit()
        self.previous_edit.setPlaceholderText("前文/已写内容（续写时填写）")
        self.previous_edit.setFixedHeight(96)

        options_row = QHBoxLayout()
        self.naturalize_check = QCheckBox("语言自然化")
        self.style_rewrite_check = QCheckBox("文风参考改写")
        self.thinking_check = QCheckBox("思考模式")
        options_row.addWidget(self.naturalize_check)
        options_row.addWidget(self.style_rewrite_check)
        options_row.addWidget(self.thinking_check)
        options_widget = QWidget()
        options_widget.setLayout(options_row)

        self.corpus_combo = QComboBox()
        self.corpus_combo.setToolTip("文风参考改写使用的语料库")

        self.generate_button = QPushButton("生成文章")
        self.generate_button.clicked.connect(self._on_generate)
        self.status_label = QLabel("")

        form.addRow("AI 服务", self.provider_combo)
        form.addRow("模型", self.model_combo)
        form.addRow("标题", self.title_edit)
        form.addRow("访问密钥", self.api_key_edit)
        form.addRow("启用模板", self.template_list)
        form.addRow("自定义前缀", self.prefix_edit)
        form.addRow("输出要求", self.suffix_edit)
        form.addRow("前文", self.previous_edit)
        form.addRow("可选项", options_widget)
        form.addRow("文风语料", self.corpus_combo)
        form.addRow(self.generate_button)
        form.addRow(self.status_label)

        # 右：阶段结果
        self.stage_tabs = QTabWidget(splitter)
        self.stage_editors: dict[str, QPlainTextEdit] = {}
        for stage, label in _STAGE_LABELS + (("final", "最终成稿"),):
            editor = QPlainTextEdit()
            editor.setReadOnly(True)
            self.stage_editors[stage] = editor
            self.stage_tabs.addTab(editor, label)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

    # ---- 数据加载 ----
    def reload(self) -> None:
        self._load_providers()
        self._load_templates()
        self._load_corpora()

    def _load_providers(self) -> None:
        try:
            self._providers = self._client.list_providers()
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        self.provider_combo.blockSignals(True)
        self.provider_combo.clear()
        for provider in self._providers:
            self.provider_combo.addItem(provider["name"], userData=provider["id"])
        self.provider_combo.blockSignals(False)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        if self._providers:
            self._on_provider_changed(0)

    def _on_provider_changed(self, index: int) -> None:
        if not (0 <= index < len(self._providers)):
            return
        self.model_combo.clear()
        for model in self._providers[index]["models"]:
            self.model_combo.addItem(model["name"], userData=model["id"])

    def _load_templates(self) -> None:
        try:
            templates = self._client.list_templates()
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        self.template_list.clear()
        for template in templates:
            label = f"[{template['category']}] {template['name']}"
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, template["id"])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            self.template_list.addItem(item)

    def _load_corpora(self) -> None:
        try:
            corpora = self._client.list_corpora()
        except ApiError:
            corpora = []
        self.corpus_combo.clear()
        self.corpus_combo.addItem("（不使用语料）", userData=None)
        for corpus in corpora:
            self.corpus_combo.addItem(corpus["name"], userData=corpus["id"])

    # ---- 生成 ----
    def _checked_template_ids(self) -> list[int]:
        ids = []
        for row in range(self.template_list.count()):
            item = self.template_list.item(row)
            if item.checkState() == Qt.Checked:
                ids.append(item.data(Qt.UserRole))
        return ids

    def _on_generate(self) -> None:
        provider_id = self.provider_combo.currentData()
        model_id = self.model_combo.currentData()
        if not provider_id or not model_id:
            self.status_label.setText("请先选择 AI 服务与模型。")
            return
        if not self.api_key_edit.text().strip():
            self.status_label.setText("请填写该服务的访问密钥。")
            return
        template_ids = self._checked_template_ids()
        if not template_ids and not self.previous_edit.toPlainText().strip():
            self.status_label.setText("请至少勾选一个模板或填写前文。")
            return

        corpus_id = self.corpus_combo.currentData()
        payload = {
            "provider_id": provider_id,
            "model_id": model_id,
            "api_key": self.api_key_edit.text().strip(),
            "template_ids": template_ids,
            "custom_prefix": self.prefix_edit.toPlainText(),
            "custom_suffix": self.suffix_edit.toPlainText(),
            "previous_article": self.previous_edit.toPlainText(),
            "title": self.title_edit.text().strip() or "未命名",
            "thinking": self.thinking_check.isChecked(),
            "naturalize": {"enabled": self.naturalize_check.isChecked()},
            "style_rewrite": {
                "enabled": self.style_rewrite_check.isChecked(),
                "corpus_id": corpus_id if self.style_rewrite_check.isChecked() else None,
            },
        }

        self.generate_button.setEnabled(False)
        self.status_label.setText("正在生成……")
        self._worker = GenerateWorker(self._client, payload, self)
        self._worker.finished_ok.connect(self._on_generated)
        self._worker.failed.connect(self._on_generate_failed)
        self._worker.start()

    def _on_generated(self, result: dict) -> None:
        self.generate_button.setEnabled(True)
        self.status_label.setText("生成完成。")
        for stage, _label in _STAGE_LABELS:
            stage_data = result.get("stages", {}).get(stage)
            self.stage_editors[stage].setPlainText(
                stage_data.get("content", "") if stage_data else "（未启用或失败）"
            )
        self.stage_editors["final"].setPlainText(result.get("final_text", ""))
        warnings = result.get("warnings") or []
        if warnings:
            self.status_label.setText("生成完成（有提示）：" + "；".join(warnings[:3]))
        self.stage_tabs.setCurrentWidget(self.stage_editors["final"])

    def _on_generate_failed(self, message: str) -> None:
        self.generate_button.setEnabled(True)
        self.status_label.setText(f"生成失败：{message}")
