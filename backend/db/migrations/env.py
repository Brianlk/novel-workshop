"""Alembic 迁移环境。

用法：
- 生成迁移：alembic revision --autogenerate -m "说明"
- 应用迁移：alembic upgrade head
- 桌面端启动时可编程调用 upgrade head。
"""
from __future__ import annotations

from alembic import context
from sqlalchemy import pool

from backend.db.base import Base
from backend.db import entities  # noqa: F401  注册全部实体
from backend.settings import get_settings

config = context.config

target_metadata = Base.metadata


def _database_url() -> str:
    return get_settings().database_url


def run_migrations_offline() -> None:
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    from pathlib import Path

    from sqlalchemy import create_engine

    url = _database_url()
    if url.startswith("sqlite:///") and ":memory:" not in url:
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        url,
        poolclass=pool.NullPool,
        connect_args={"timeout": 30},
    )
    with engine.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=True,
        )
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
