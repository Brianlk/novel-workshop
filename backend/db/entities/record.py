"""生成记录域实体：一次生成任务与其各阶段产物、应用级键值设置。"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import Base, TimestampMixin, utcnow
from backend.db.entities.project import Project

# 管线阶段
STAGE_NAMES = ("draft", "naturalize", "style_rewrite")


class GenerationRecord(TimestampMixin, Base):
    """一次文章生成任务；各阶段正文独立成行而非堆叠在列上。"""

    __tablename__ = "generation_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(500), default="未命名", nullable=False)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("projects.id", ondelete="SET NULL"), nullable=True, index=True
    )
    chapter_id: Mapped[int | None] = mapped_column(
        ForeignKey("chapters.id", ondelete="SET NULL"), nullable=True, index=True
    )
    provider_id: Mapped[str] = mapped_column(String(50), default="", nullable=False)
    model_id: Mapped[str] = mapped_column(String(100), default="", nullable=False)
    thinking_enabled: Mapped[bool] = mapped_column(default=False, nullable=False)
    template_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    rating: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    is_pinned: Mapped[bool] = mapped_column(default=False, nullable=False)

    project: Mapped[Project | None] = relationship(back_populates="records")
    stages: Mapped[list[GenerationStage]] = relationship(
        back_populates="record", cascade="all, delete-orphan", order_by="GenerationStage.stage_order"
    )

    def stage_output(self, name: str) -> StageOutput | None:
        for stage in self.stages:
            if stage.stage_name == name:
                return StageOutput(
                    stage=stage.stage_name,
                    content=stage.content,
                    prompt=stage.prompt,
                    reasoning=stage.reasoning,
                    ok=stage.status == "ok",
                )
        return None

    @property
    def final_content(self) -> str:
        for name in reversed(STAGE_NAMES):
            output = self.stage_output(name)
            if output and output.content:
                return output.content
        return ""


class GenerationStage(Base):
    """一个管线阶段的持久化结果。"""

    __tablename__ = "generation_stages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    record_id: Mapped[int] = mapped_column(
        ForeignKey("generation_records.id", ondelete="CASCADE"), nullable=False, index=True
    )
    stage_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    stage_name: Mapped[str] = mapped_column(String(30), nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="ok", nullable=False)  # ok / skipped / failed
    error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    content: Mapped[str] = mapped_column(Text, default="", nullable=False)
    prompt: Mapped[str] = mapped_column(Text, default="", nullable=False)
    reasoning: Mapped[str] = mapped_column(Text, default="", nullable=False)
    usage: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)

    record: Mapped[GenerationRecord] = relationship(back_populates="stages")


class StageOutput:
    """阶段结果的轻量视图对象（非 ORM）。"""

    def __init__(self, stage: str, content: str, prompt: str = "", reasoning: str = "", ok: bool = True):
        self.stage = stage
        self.content = content
        self.prompt = prompt
        self.reasoning = reasoning
        self.ok = ok


class AppSetting(Base):
    """应用级键值设置；不存放任何凭证。"""

    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[str] = mapped_column(Text, default="", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)
