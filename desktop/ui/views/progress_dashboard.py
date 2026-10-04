"""写作进度看板视图：项目统计、状态分布与章节明细。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from desktop.core.api_client import ApiClient, ApiError

STATUS_LABELS = (
    ("planned", "规划中"),
    ("drafting", "起草中"),
    ("revising", "修订中"),
    ("done", "已完成"),
)


class ProgressDashboardView(QWidget):
    def __init__(self, client: ApiClient, parent=None):
        super().__init__(parent)
        self._client = client
        self._report: dict = {}
        self._build_ui()
        self.reload_projects()

    # ---- 界面 ----
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self.project_combo = QComboBox()
        self.project_combo.currentIndexChanged.connect(self._on_project_changed)
        refresh = QPushButton("刷新")
        refresh.clicked.connect(self.reload_projects)
        top.addWidget(QLabel("项目："))
        top.addWidget(self.project_combo, stretch=1)
        top.addWidget(refresh)
        layout.addLayout(top)

        # 汇总
        stats_box = QGroupBox("总体进度")
        stats_grid = QGridLayout(stats_box)
        self.total_words_label = QLabel("总字数：-")
        self.target_words_label = QLabel("目标字数：-")
        self.word_progress_bar = QProgressBar()
        self.word_progress_bar.setRange(0, 100)
        self.chapter_progress_bar = QProgressBar()
        self.chapter_progress_bar.setRange(0, 100)
        self.recent_label = QLabel("近期活动：-")
        stats_grid.addWidget(self.total_words_label, 0, 0)
        stats_grid.addWidget(self.target_words_label, 0, 1)
        stats_grid.addWidget(QLabel("字数进度"), 1, 0)
        stats_grid.addWidget(self.word_progress_bar, 1, 1)
        stats_grid.addWidget(QLabel("章节完成"), 2, 0)
        stats_grid.addWidget(self.chapter_progress_bar, 2, 1)
        stats_grid.addWidget(self.recent_label, 3, 0, 1, 2)
        layout.addWidget(stats_box)

        # 状态分布
        status_box = QGroupBox("章节状态分布")
        status_grid = QGridLayout(status_box)
        self.status_bars: dict[str, QProgressBar] = {}
        for row, (status, label) in enumerate(STATUS_LABELS):
            status_grid.addWidget(QLabel(label), row, 0)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setFormat("%v / %m")
            self.status_bars[status] = bar
            status_grid.addWidget(bar, row, 1)
        layout.addWidget(status_box)

        # 章节明细
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["章节", "状态", "字数", "目标", "版本数"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        layout.addWidget(self.table, stretch=1)

        self.status_label = QLabel("")
        layout.addWidget(self.status_label)

    # ---- 数据 ----
    def reload_projects(self) -> None:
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
        else:
            self.status_label.setText("还没有项目，请先在左侧创建。")

    def _on_project_changed(self, index: int) -> None:
        project_id = self.project_combo.itemData(index)
        if project_id is None:
            return
        try:
            self._report = self._client.project_progress(project_id)
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        self._render(self._report)

    def _render(self, report: dict) -> None:
        total = report.get("total_words", 0)
        target = report.get("target_words", 0)
        self.total_words_label.setText(f"总字数：{total}")
        self.target_words_label.setText(f"目标字数：{target if target else '未设置'}")
        self._set_ratio(self.word_progress_bar, report.get("word_progress"))
        self._set_ratio(self.chapter_progress_bar, report.get("chapter_progress"))

        chapter_count = report.get("chapter_count", 0)
        counts = report.get("status_counts", {})
        for status, bar in self.status_bars.items():
            bar.setRange(0, max(chapter_count, 1))
            bar.setValue(counts.get(status, 0))

        days = report.get("recent_window_days", 7)
        self.recent_label.setText(
            f"近 {days} 天：保存 {report.get('recent_versions', 0)} 个版本，"
            f"约 {report.get('recent_words', 0)} 字。"
        )

        chapters = report.get("chapters", [])
        self.table.setRowCount(len(chapters))
        status_names = dict(STATUS_LABELS)
        for row, chapter in enumerate(chapters):
            values = [
                chapter.get("title", ""),
                status_names.get(chapter.get("status", ""), chapter.get("status", "")),
                str(chapter.get("word_count", 0)),
                str(chapter.get("target_words", 0)) if chapter.get("target_words") else "-",
                str(chapter.get("version_count", 0)),
            ]
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                if column > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, column, item)
        self.status_label.setText(f"{report.get('project', {}).get('name', '')} · 共 {chapter_count} 章")

    @staticmethod
    def _set_ratio(bar: QProgressBar, ratio) -> None:
        if ratio is None:
            bar.setRange(0, 0)  # 无目标时不显示比例
            bar.setFormat("未设置")
            return
        bar.setRange(0, 100)
        bar.setFormat("%p%")
        bar.setValue(min(100, round(ratio * 100)))
