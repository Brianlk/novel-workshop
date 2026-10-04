"""首次启动的入门示例数据（v2 全新文案，与旧版示例无继承关系）。

幂等：已存在同名项目时跳过，不重复写入。
"""
from __future__ import annotations

import json

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db.entities import Chapter, Character, CharacterRelation, Project, Template

STARTER_PROJECT_NAME = "示例作品《雾岛来信》"

_TEMPLATES = (
    ("character", "人物：沈栖迟", "守灯塔的老人，寡言，惯用省略句，讨厌被打听过去。"),
    ("character", "人物：程一苇", "前来接管气象站的年轻观测员，话多，喜欢在叙述里夹带自我辩解。"),
    ("background", "背景：雾岛气象站", "孤悬海外的观测点，一年里大半时间被浓雾封锁，补给船每月一班。"),
    ("plot", "剧情：第一卷主线", "程一苇发现灯塔日志里夹着一批不该存在的旧信，追查之下牵出沈栖迟三十年前的一次风暴记录。"),
    ("example", "范文：旧信开篇", "信是潮气重的。字一行一行洇开去，像有人隔着三十年的雾，慢慢把话说给你听。"),
    ("constraint", "约束：本卷写作要求", "叙事视角限定第三人称贴程一苇；每章结尾留一个未解的小钩子；避免现代网络用语。"),
)

_CHARACTERS = (
    ("沈栖迟", ["老沈", "灯塔看守"], "protagonist", "守岛三十年。左耳在旧风暴中失聪，因此说话声音偏大。"),
    ("程一苇", ["小程"], "protagonist", "气象学专业毕业。惯于用数据说话，却在旧信面前步步失据。"),
)

_RELATIONS = (
    ("沈栖迟", "程一苇", "mentor", "从戒备到托付，旧信是两人关系的转折点。"),
    ("程一苇", "沈栖迟", "investigator", "追查旧信来源，一度怀疑沈栖迟隐瞒了事故真相。"),
)

_CHAPTERS = (
    ("第一章 潮信", 1, "drafting", 3000, "程一苇抵达雾岛，第一夜在气象站听见灯塔的钟声。"),
    ("第二章 三十年前的风速记录", 2, "planned", 3000, "旧日志缺页，风速数字被人用铅笔涂改过。"),
)


def seed_if_empty(session: Session) -> bool:
    """写入示例数据；已存在时返回 False。"""
    existing = session.scalar(select(Project).where(Project.name == STARTER_PROJECT_NAME))
    if existing is not None:
        return False

    project = Project(
        name=STARTER_PROJECT_NAME,
        summary="入门示例：一个关于旧信、浓雾与守塔人的中篇故事骨架，配合示例模板演示完整生成链路。",
    )
    session.add(project)
    session.flush()

    for order, (title, order_index, status, target, synopsis) in enumerate(_CHAPTERS, start=1):
        session.add(
            Chapter(
                project_id=project.id,
                title=title,
                order_index=order_index,
                status=status,
                target_words=target,
                synopsis=synopsis,
            )
        )

    character_ids: dict[str, int] = {}
    for name, aliases, role, profile in _CHARACTERS:
        entity = Character(
            project_id=project.id,
            name=name,
            aliases=json.dumps(aliases, ensure_ascii=False),
            role=role,
            profile=profile,
        )
        session.add(entity)
        session.flush()
        character_ids[name] = entity.id

    for source, target, kind, description in _RELATIONS:
        session.add(
            CharacterRelation(
                project_id=project.id,
                source_id=character_ids[source],
                target_id=character_ids[target],
                kind=kind,
                description=description,
            )
        )

    for order, (category, name, content) in enumerate(_TEMPLATES, start=1):
        session.add(
            Template(
                name=name,
                category=category,
                content=content,
                description="入门示例",
                sort_order=order,
            )
        )

    return True
