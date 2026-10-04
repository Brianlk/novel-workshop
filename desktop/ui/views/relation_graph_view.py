"""角色关系图谱视图：QGraphicsScene 自绘节点与关系边。

- 节点按角色定位，圆环布局，可拖动；
- 边为带箭头的有向线段，中点显示关系类型；
- 点击节点或边在下方显示详情。
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QPen, QPainter, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsPolygonItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from desktop.core.api_client import ApiClient, ApiError

ROLE_COLORS = {
    "protagonist": QColor("#3d6fb4"),
    "antagonist": QColor("#b4503d"),
    "supporting": QColor("#5d8a66"),
    "minor": QColor("#8a8a8a"),
}
DEFAULT_NODE_COLOR = QColor("#777777")
EDGE_COLOR = QColor("#555555")
ARROW_SIZE = 12.0


class _NodeItem(QGraphicsEllipseItem):
    """角色节点：椭圆 + 名字，可拖动并通知关联边刷新。"""

    def __init__(self, character: dict, radius: float, parent=None):
        super().__init__(-radius, -radius / 1.6, radius * 2, radius / 1.6 * 2, parent)
        self.character = character
        self.edges: list[_EdgeItem] = []
        color = ROLE_COLORS.get(character.get("role", ""), DEFAULT_NODE_COLOR)
        self.setBrush(QBrush(color.lighter(165)))
        self.setPen(QPen(color, 2))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.setToolTip(self._tooltip())
        label = QGraphicsSimpleTextItem(character.get("name", "?"), self)
        label.setPos(-label.boundingRect().width() / 2, -label.boundingRect().height() / 2)

    def _tooltip(self) -> str:
        role = self.character.get("role", "supporting")
        aliases = "、".join(self.character.get("aliases") or [])
        parts = [f"身份：{role}"]
        if aliases:
            parts.append(f"别名：{aliases}")
        if self.character.get("profile"):
            parts.append(self.character["profile"])
        return "\n".join(parts)

    def center(self) -> QPointF:
        return self.mapToScene(0.0, 0.0)

    def add_edge(self, edge: "_EdgeItem") -> None:
        self.edges.append(edge)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            for edge in self.edges:
                edge.update_geometry()
        return super().itemChange(change, value)


class _EdgeItem:
    """有向关系边：线段 + 箭头 + 关系类型标签。"""

    def __init__(self, relation: dict, source: _NodeItem, target: _NodeItem, scene: QGraphicsScene):
        self.relation = relation
        self.source = source
        self.target = target
        self.line = QGraphicsLineItem()
        self.line.setPen(QPen(EDGE_COLOR, 1.6))
        self.line.setZValue(-1)
        self.line.setToolTip(relation.get("description") or relation.get("kind", ""))
        self.arrow = QGraphicsPolygonItem()
        self.arrow.setBrush(QBrush(EDGE_COLOR))
        self.arrow.setPen(QPen(EDGE_COLOR, 1))
        self.arrow.setToolTip(self.line.toolTip())
        self.label = QGraphicsSimpleTextItem(relation.get("kind", ""))
        self.label.setBrush(QBrush(QColor("#333333")))
        self.label.setToolTip(self.line.toolTip())
        scene.addItem(self.line)
        scene.addItem(self.arrow)
        scene.addItem(self.label)
        source.add_edge(self)
        target.add_edge(self)
        self.update_geometry()

    def update_geometry(self) -> None:
        start = self.source.center()
        end = self.target.center()
        direction = end - start
        length = math.hypot(direction.x(), direction.y())
        if length < 1e-6:
            self.line.setLine(start.x(), start.y(), end.x(), end.y())
            return
        unit = direction / length
        # 端点收缩到节点边缘附近
        start_edge = start + unit * _node_reach(self.source, unit)
        end_edge = end - unit * (_node_reach(self.target, -unit) + ARROW_SIZE * 0.6)
        self.line.setLine(start_edge.x(), start_edge.y(), end_edge.x(), end_edge.y())

        tip = end - unit * _node_reach(self.target, -unit)
        base = end_edge
        perp = QPointF(-unit.y(), unit.x()) * (ARROW_SIZE * 0.45)
        self.arrow.setPolygon(QPolygonF([tip, base + perp, base - perp]))

        middle = (start_edge + end_edge) / 2 - QPointF(0, self.label.boundingRect().height() / 2)
        self.label.setPos(middle - QPointF(self.label.boundingRect().width() / 2, 0))


def _node_reach(node: _NodeItem, direction: QPointF) -> float:
    """沿 direction 方向从节点中心到边缘的近似距离。"""
    rect = node.boundingRect()
    dx = direction.x() * rect.width() / 2
    dy = direction.y() * rect.height() / 2
    return math.hypot(dx, dy)


class RelationGraphView(QWidget):
    def __init__(self, client: ApiClient, parent=None):
        super().__init__(parent)
        self._client = client
        self._characters: list[dict] = []
        self._relations: list[dict] = []
        self._build_ui()
        self.reload()

    # ---- 界面 ----
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self.project_combo = QComboBox()
        self.project_combo.currentIndexChanged.connect(self._on_project_changed)
        refresh = QPushButton("刷新图谱")
        refresh.clicked.connect(self._on_project_changed_by_refresh)
        top.addWidget(QLabel("项目："))
        top.addWidget(self.project_combo, stretch=1)
        top.addWidget(refresh)
        layout.addLayout(top)

        llm_box = QGroupBox("从章节抽取角色关系")
        llm_form = QFormLayout(llm_box)
        self.provider_combo = QComboBox()
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        self.model_combo = QComboBox()
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("仅本次会话使用，不会保存")
        extract = QPushButton("开始抽取")
        extract.clicked.connect(self._on_extract)
        llm_form.addRow("服务：", self.provider_combo)
        llm_form.addRow("模型：", self.model_combo)
        llm_form.addRow("密钥：", self.api_key_edit)
        llm_form.addRow(extract)
        layout.addWidget(llm_box)

        self.scene = QGraphicsScene(self)
        self.view = QGraphicsView(self.scene)
        self.view.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        layout.addWidget(self.view, stretch=1)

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
            self._load_graph(self.project_combo.itemData(0))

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
        self._load_graph(self.project_combo.itemData(index))

    def _on_project_changed_by_refresh(self) -> None:
        self._load_graph(self.project_combo.currentData())

    def _load_graph(self, project_id) -> None:
        self._characters, self._relations = [], []
        self.scene.clear()
        if project_id is None:
            return
        try:
            overview = self._client.project_overview(project_id)
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        self._characters = overview.get("characters", [])
        self._relations = overview.get("relations", [])
        self._render_graph()

    # ---- 绘图 ----
    def _render_graph(self) -> None:
        self.scene.clear()
        characters = self._characters
        relations = self._relations
        if not characters:
            self.status_label.setText("该项目还没有角色档案。")
            return

        degree: dict[int, int] = {}
        for relation in relations:
            degree[relation["source_id"]] = degree.get(relation["source_id"], 0) + 1
            degree[relation["target_id"]] = degree.get(relation["target_id"], 0) + 1

        count = len(characters)
        radius = max(170.0, 42.0 * count)
        nodes: dict[int, _NodeItem] = {}
        for index, character in enumerate(characters):
            node_radius = 34 + min(14, 5 * degree.get(character["id"], 0))
            node = _NodeItem(character, node_radius)
            angle = 2 * math.pi * index / count - math.pi / 2
            node.setPos(math.cos(angle) * radius, math.sin(angle) * radius)
            self.scene.addItem(node)
            nodes[character["id"]] = node

        for relation in relations:
            source = nodes.get(relation.get("source_id"))
            target = nodes.get(relation.get("target_id"))
            if source is None or target is None:
                continue
            _EdgeItem(relation, source, target, self.scene)

        self.scene.setSceneRect(self.scene.itemsBoundingRect().adjusted(-30, -30, 30, 30))
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.status_label.setText(f"{count} 个角色，{len(relations)} 条关系。拖动节点可调整布局。")

    # ---- 动作 ----
    def _on_extract(self) -> None:
        project_id = self.project_combo.currentData()
        provider_id = self.provider_combo.currentData()
        model_id = self.model_combo.currentData()
        api_key = self.api_key_edit.text().strip()
        if project_id is None:
            self.status_label.setText("请先选择项目。")
            return
        if not (provider_id and model_id and api_key):
            self.status_label.setText("请选择服务、模型并填写密钥。")
            return
        try:
            outcome = self._client.extract_relations(
                project_id,
                {"provider_id": provider_id, "model_id": model_id, "api_key": api_key},
            )
        except ApiError as exc:
            self.status_label.setText(str(exc))
            return
        warnings = outcome.get("warnings") or []
        self._load_graph(project_id)
        self.status_label.setText(
            f"抽取完成：新建角色 {outcome.get('characters_created', 0)}，"
            f"匹配既有 {outcome.get('characters_matched', 0)}，"
            f"新增关系 {outcome.get('relations_created', 0)}。"
            + (f"（{'；'.join(warnings)}）" if warnings else "")
        )
