"""提示词素材域实体：模板与范例风格卡。"""
from __future__ import annotations

from sqlalchemy import ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import Base, TimestampMixin

TEMPLATE_CATEGORY_IDS = ("character", "background", "plot", "example", "constraint")
STYLE_STRENGTHS = ("light", "medium", "strict")


class Template(TimestampMixin, Base):
    """一段可复用的设定/约束/范文素材。"""

    __tablename__ = "templates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(50), default="constraint", nullable=False, index=True)
    content: Mapped[str] = mapped_column(Text, default="", nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    is_favorite: Mapped[bool] = mapped_column(default=False, nullable=False)
    sort_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    style_card: Mapped[StyleCard | None] = relationship(
        back_populates="template", cascade="all, delete-orphan", uselist=False
    )


class StyleCard(TimestampMixin, Base):
    """从范例模板提取的结构化风格卡（少量范例的智能风格链）。"""

    __tablename__ = "style_cards"
    __table_args__ = (UniqueConstraint("template_id", name="uq_style_card_template"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    template_id: Mapped[int] = mapped_column(
        ForeignKey("templates.id", ondelete="CASCADE"), nullable=False
    )
    template_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    source_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    feature_version: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    card_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    excerpts_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="pending", nullable=False)
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)

    template: Mapped[Template] = relationship(back_populates="style_card")
