"""章节摘要视图：选择章节、调用 LLM 生成梗概并写回。"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from desktop.core.api_client import ApiClient, ApiError


class SummaryView(QWidget):
    def __init__(self, client: ApiClient, parent=None):
        super().__init__(parent)
        self._client = client
        self._chapters: list[dict] = []
        self._build_ui()
        self.reload()

    # ---- 界面 ----
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        select_box = QGroupBox("章节")
        select_form = QFormLayout(select_box)
        self.project_combo = QComboBox()
        self.project_combo.currentIndexChanged.connect(self._on_project_changed)
        self.chapter_combo = QComboBox()
        select_form.addRow("项目：", self.project_combo)
        select_form.addRow("章节：", self.chapter_combo)
        layout.addWidget(select_box)

        llm_box = QGroupBox("AI 服务")
        llm_form = QFormLayout(llm_box)
        self.provider_combo = QComboBox()
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        self.model_combo = QComboBox()
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("仅本次会话使用，不会保存")
        llm_form.addRow("服务：", self.provider_combo)
        llm_form.addRow("模型：", self.model_combo)
        llm_form.addRow("密钥：", self.api_key_edit)
        layout.addWidget(llm_box)

        actions = QHBoxLayout()
        self.generate_button = QPushButton("生成摘要")
        self.generate_button.clicked.connect(self._on_generate)
        self.save_check = QCheckBox("生成后自动写回章节梗概")
        self.save_check.setChecked(True)
        self.save_button = QPushButton("把当前文本保存为章节梗概")
        self.save_button.clicked.connect(self._on_save)
        actions.addWidget(self.generate_button)
        actions.addWidget(self.save_check)
        actions.addStretch(1)
        actions.addWidget(self.save_button)
        layout.addLayout(actions)

        self.synopsis_edit = QPlainTextEdit()
        self.synopsis_edit.setPlaceholderText("章节梗概……可先人工修改再保存。")
        layout.addWidget(self.synopsis_edit, stretch=1)

        self.status_label = QLabel("")
        layout.addWidget(self.status_label)

    # ---- 数据 ----
    def reload(self) -> None:
        try:
            projects = self._client.list_projects()
            providers = self._client.list_providers()
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        self.project_combo.blockSignals(True)
        self.project_combo.clear()
        for project in projects:
            self.project_combo.addItem(project["name"], userData=project["id"])
        self.project_combo.blockSignals(False)

        self.provider_combo.blockSignals(True)
        self.provider_combo.clear()
        for provider in providers:
            self.provider_combo.addItem(provider["name"], userData=provider["id"])
        self.provider_combo.blockSignals(False)
        self._on_provider_changed(0)

        if projects:
            self._on_project_changed(0)

    def _on_provider_changed(self, index: int) -> None:
        provider_id = self.provider_combo.itemData(index)
        self.model_combo.clear()
        if provider_id is None:
            return
        try:
            providers = self._client.list_providers()
        except ApiError:
            return
        provider = next((p for p in providers if p["id"] == provider_id), None)
        for model in (provider or {}).get("models", []):
            self.model_combo.addItem(model["name"], userData=model["id"])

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
        if self._chapters:
            self._show_existing_synopsis(self._chapters[0])

    def _current_chapter_id(self) -> int | None:
        return self.chapter_combo.currentData()

    def _show_existing_synopsis(self, chapter: dict) -> None:
        self.synopsis_edit.setPlainText(chapter.get("synopsis", ""))

    # ---- 动作 ----
    def _on_generate(self) -> None:
        chapter_id = self._current_chapter_id()
        if chapter_id is None:
            self.status_label.setText("请先选择章节。")
            return
        provider_id = self.provider_combo.currentData()
        model_id = self.model_combo.currentData()
        api_key = self.api_key_edit.text().strip()
        if not (provider_id and model_id and api_key):
            self.status_label.setText("请选择服务、模型并填写密钥。")
            return
        payload = {
            "provider_id": provider_id,
            "model_id": model_id,
            "api_key": api_key,
            "save": self.save_check.isChecked(),
        }
        self.generate_button.setEnabled(False)
        try:
            result = self._client.summarize_chapter(chapter_id, payload)
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        finally:
            self.generate_button.setEnabled(True)
        self.synopsis_edit.setPlainText(result["synopsis"])
        note = "（分块摘要）" if result.get("chunked") else ""
        budget = (result.get("budget_reports") or [{}])[0]
        self.status_label.setText(
            f"已生成{note}：{result.get('chunk_count', 1)} 次摘要，"
            f"输入约 {budget.get('input_tokens', 0)} token（{budget.get('status', '')}）。"
        )

    def _on_save(self) -> None:
        chapter_id = self._current_chapter_id()
        if chapter_id is None:
            self.status_label.setText("请先选择章节。")
            return
        try:
            self._client.update_chapter(chapter_id, {"synopsis": self.synopsis_edit.toPlainText()})
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        self.status_label.setText("已保存为章节梗概。")
