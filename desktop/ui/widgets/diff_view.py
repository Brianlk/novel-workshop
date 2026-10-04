"""双栏文本差异控件：左旧右新，段落级对齐 + 行内高亮。

数据结构（hunks）与后端 diff 端点返回一致：
    [{"kind": equal/replace/insert/delete, "old_text": ..., "new_text": ...,
      "segments": [{"kind": equal/insert/delete, "text": ...}]}]
"""
from __future__ import annotations

from PySide6.QtGui import QColor, QTextCursor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import Qt

# 高亮配色：删除红、新增绿、整段修改黄、行内修改加深
_DELETE_BG = QColor("#f8d7da")
_INSERT_BG = QColor("#d4edda")
_REPLACE_BG = QColor("#fff3cd")
_DELETE_INLINE = QColor("#f1b0b7")
_INSERT_INLINE = QColor("#a8d8a0")


class _Side:
    """单侧文本的拼装状态：正文 + 高亮区间。"""

    def __init__(self) -> None:
        self.text: str = ""
        self.ranges: list[tuple[int, int, QColor]] = []

    def append(self, paragraph: str, color: QColor | None = None) -> None:
        if not paragraph:
            return
        if self.text:
            self.text += "\n\n"
        start = len(self.text)
        self.text += paragraph
        if color is not None:
            self.ranges.append((start, start + len(paragraph), color))

    def append_inline(self, paragraph: str, segments: list[dict], color: QColor) -> None:
        """追加整段（弱高亮），并对其中的行内差异段加色。"""
        self.append(paragraph, _REPLACE_BG)
        base = len(self.text) - len(paragraph)
        offset = 0
        for segment in segments:
            kind = segment.get("kind", "equal")
            length = len(segment.get("text", ""))
            if kind == "insert":
                self.ranges.append((base + offset, base + offset + length, color))
            offset += length


class DiffView(QWidget):
    """双栏差异展示；左右滚动条按比例同步。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._syncing = False
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        header = QHBoxLayout()
        self.old_header = QLabel("旧版本")
        self.new_header = QLabel("新版本")
        self.old_header.setAlignment(Qt.AlignCenter)
        self.new_header.setAlignment(Qt.AlignCenter)
        header.addWidget(self.old_header)
        header.addWidget(self.new_header)
        layout.addLayout(header)

        splitter = QSplitter(Qt.Horizontal, self)
        self.old_edit = QPlainTextEdit()
        self.new_edit = QPlainTextEdit()
        for edit in (self.old_edit, self.new_edit):
            edit.setReadOnly(True)
            edit.setPlaceholderText("选择两个版本后点击“对比”。")
        splitter.addWidget(self.old_edit)
        splitter.addWidget(self.new_edit)
        layout.addWidget(splitter, stretch=1)

        self._sync_scrollbars(self.old_edit, self.new_edit)
        self._sync_scrollbars(self.new_edit, self.old_edit)

    def _sync_scrollbars(self, source: QPlainTextEdit, target: QPlainTextEdit) -> None:
        source_bar = source.verticalScrollBar()
        target_bar = target.verticalScrollBar()

        def on_scrolled(value: int) -> None:
            if self._syncing:
                return
            self._syncing = True
            try:
                span = source_bar.maximum()
                if span <= 0:
                    target_bar.setValue(0)
                else:
                    target_bar.setValue(round(value / span * target_bar.maximum()))
            finally:
                self._syncing = False

        source_bar.valueChanged.connect(on_scrolled)

    # ---- 数据 ----
    def clear(self) -> None:
        self.old_edit.clear()
        self.new_edit.clear()
        self.old_edit.setExtraSelections([])
        self.new_edit.setExtraSelections([])
        self.old_header.setText("旧版本")
        self.new_header.setText("新版本")

    def set_headers(self, old_label: str, new_label: str) -> None:
        self.old_header.setText(f"旧版本：{old_label}")
        self.new_header.setText(f"新版本：{new_label}")

    def set_hunks(self, hunks: list[dict]) -> dict:
        """渲染差异；返回统计 {insert, delete, replace}（段数）。"""
        old, new = _Side(), _Side()
        stats = {"insert": 0, "delete": 0, "replace": 0}
        for hunk in hunks:
            kind = hunk.get("kind", "equal")
            if kind == "equal":
                old.append(hunk.get("old_text", ""))
                new.append(hunk.get("new_text", ""))
            elif kind == "delete":
                old.append(hunk.get("old_text", ""), _DELETE_BG)
                stats["delete"] += 1
            elif kind == "insert":
                new.append(hunk.get("new_text", ""), _INSERT_BG)
                stats["insert"] += 1
            elif kind == "replace":
                segments = hunk.get("segments") or []
                old.append_inline(hunk.get("old_text", ""), segments, _DELETE_INLINE)
                new.append_inline(hunk.get("new_text", ""), segments, _INSERT_INLINE)
                stats["replace"] += 1
        self._render(self.old_edit, old)
        self._render(self.new_edit, new)
        return stats

    def _render(self, edit: QPlainTextEdit, side: _Side) -> None:
        edit.setPlainText(side.text)
        selections = []
        for start, end, color in side.ranges:
            cursor = edit.textCursor()
            cursor.setPosition(start)
            cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            selection = QTextEdit.ExtraSelection()
            selection.cursor = cursor
            selection.format.setBackground(color)
            selections.append(selection)
        edit.setExtraSelections(selections)
