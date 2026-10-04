"""提示词模板的增删改查。"""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db.entities import TEMPLATE_CATEGORY_IDS, Template


def list_templates(session: Session, category: str | None = None) -> list[Template]:
    query = select(Template).order_by(Template.sort_order, Template.id)
    if category:
        query = query.where(Template.category == category)
    return list(session.scalars(query))


def create_template(
    session: Session,
    name: str,
    category: str,
    content: str,
    description: str = "",
    sort_order: int = 0,
) -> Template:
    if category not in TEMPLATE_CATEGORY_IDS:
        raise ValueError("未知的模板分类。")
    if not name.strip():
        raise ValueError("模板名称不能为空。")
    template = Template(
        name=name.strip(),
        category=category,
        content=content,
        description=description,
        sort_order=sort_order,
    )
    session.add(template)
    session.flush()
    return template


def update_template(session: Session, template_id: int, **changes: object) -> Template:
    template = session.get(Template, template_id)
    if template is None:
        raise ValueError("模板不存在。")
    if "category" in changes and changes["category"] not in TEMPLATE_CATEGORY_IDS:
        raise ValueError("未知的模板分类。")
    for field_name, value in changes.items():
        if field_name in ("name", "category", "content", "description", "is_favorite", "sort_order"):
            setattr(template, field_name, value)
    session.flush()
    return template


def delete_template(session: Session, template_id: int) -> bool:
    template = session.get(Template, template_id)
    if template is None:
        return False
    session.delete(template)
    session.flush()
    return True
