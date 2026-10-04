"""本地文风引擎：特征提取、窗口聚合、内容签名、作者画像、两阶段检索。"""
from backend.services.style_engine.features import StyleAnalyzer, StyleComparator
from backend.services.style_engine.signature import ContentSignature

__all__ = ["ContentSignature", "StyleAnalyzer", "StyleComparator"]
