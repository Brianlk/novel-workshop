"""创作项目域实体：项目、章节树、角色、角色关系、文档版本。"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db.base import Base, TimestampMixin, utcnow

# 章节状态机：planned -> drafting -> revising -> done
CHAPTER_STATUSES = ("planned", "drafting", "revising", "done")

# 文档版本来源
VERSION_SOURCES = ("draft", "naturalized", "style_rewrite", "manual", "imported")


class Project(TimestampMixin, Base):
    """一部作品（长篇/合集）的顶层容器。"""

    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    is_archived: Mapped[bool] = mapped_column(default=False, nullable=False)

    chapters: Mapped[list[Chapter]] = relationship(
        back_populates="project", cascade="all, delete-orphan", order_by="Chapter.order_index"
    )
    characters: Mapped[list[Character]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    relations: Mapped[list[CharacterRelation]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    # 用字符串目标避免与生成记录实体的循环导入
    records = relationship(
        "GenerationRecord", back_populates="project", cascade="all, delete-orphan"
    )


class Chapter(TimestampMixin, Base):
    """章节树节点；parent_id 为空表示顶层章节。"""

    __tablename__ = "chapters"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    parent_id: Mapped[int | None] = mapped_column(
        ForeignKey("chapters.id", ondelete="CASCADE"), nullable=True, index=True
    )
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    order_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="planned", nullable=False)
    target_words: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    synopsis: Mapped[str] = mapped_column(Text, default="", nullable=False)

    project: Mapped[Project] = relationship(back_populates="chapters")
    versions: Mapped[list[DocumentVersion]] = relationship(
        back_populates="chapter", cascade="all, delete-orphan", order_by="DocumentVersion.created_at"
    )

    @property
    def current_version(self) -> DocumentVersion | None:
        return self.versions[-1] if self.versions else None

    @property
    def word_count(self) -> int:
        latest = self.current_version
        return len(latest.content or "") if latest else 0


class Character(TimestampMixin, Base):
    """角色档案；aliases 存 JSON 数组字符串。"""

    __tablename__ = "characters"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    aliases: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    role: Mapped[str] = mapped_column(String(50), default="supporting", nullable=False)
    profile: Mapped[str] = mapped_column(Text, default="", nullable=False)

    project: Mapped[Project] = relationship(back_populates="characters")


class CharacterRelation(TimestampMixin, Base):
    """角色之间的有向关系边，供关系图谱使用。"""

    __tablename__ = "character_relations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_id: Mapped[int] = mapped_column(
        ForeignKey("characters.id", ondelete="CASCADE"), nullable=False, index=True
    )
    target_id: Mapped[int] = mapped_column(
        ForeignKey("characters.id", ondelete="CASCADE"), nullable=False, index=True
    )
    kind: Mapped[str] = mapped_column(String(50), default="associated", nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)

    project: Mapped[Project] = relationship(back_populates="relations")
    source: Mapped[Character] = relationship(foreign_keys=[source_id])
    target: Mapped[Character] = relationship(foreign_keys=[target_id])


class DocumentVersion(Base):
    """章节正文的一个版本快照；多版本对比与回溯的数据基础。"""

    __tablename__ = "document_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    chapter_id: Mapped[int] = mapped_column(
        ForeignKey("chapters.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source: Mapped[str] = mapped_column(String(30), default="manual", nullable=False)
    label: Mapped[str] = mapped_column(String(200), default="", nullable=False)
    content: Mapped[str] = mapped_column(Text, default="", nullable=False)
    word_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(default=utcnow, index=True)

    chapter: Mapped[Chapter] = relationship(back_populates="versions")
