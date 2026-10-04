"""桌面视图包：写作进度看板、章节摘要、角色关系图谱、版本对比、导出。"""
from desktop.ui.views.export_view import ExportView
from desktop.ui.views.progress_dashboard import ProgressDashboardView
from desktop.ui.views.relation_graph_view import RelationGraphView
from desktop.ui.views.summary_view import SummaryView
from desktop.ui.views.version_compare_view import VersionCompareView

__all__ = [
    "ExportView",
    "ProgressDashboardView",
    "RelationGraphView",
    "SummaryView",
    "VersionCompareView",
]
