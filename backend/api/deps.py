"""公共依赖：数据库会话与可注入的 LLM 传输。"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from fastapi import Depends, Request
from sqlalchemy.orm import Session


def get_session(request: Request) -> Iterator[Session]:
    factory = request.app.state.session_factory
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_llm_transport(request: Request) -> Any:
    """测试通过 app.state.llm_transport 注入假传输；生产为 None。"""
    return getattr(request.app.state, "llm_transport", None)


SessionDep = Depends(get_session)
TransportDep = Depends(get_llm_transport)
