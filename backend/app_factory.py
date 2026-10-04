"""FastAPI 应用工厂：本地单用户服务，进程内随桌面端启动。"""
from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import catalog, corpora, export, generation, insights, projects, style, templates
from backend.db.base import Base
from backend.db.seed import seed_if_empty
from backend.db.session import make_engine, make_session_factory
from backend.settings import Settings, get_settings


@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    with contextlib.closing(app.state.session_factory()) as session:
        seed_if_empty(session)
        session.commit()
    yield


def create_app(settings: Settings | None = None, engine=None) -> FastAPI:
    """构建应用。engine 可注入（测试用内存库）；缺省时按设置建文件库。"""
    settings = settings or get_settings()
    if engine is None:
        Path(settings.database_path).parent.mkdir(parents=True, exist_ok=True)
        engine = make_engine(settings.database_url)
        Base.metadata.create_all(engine)

    app = FastAPI(
        title="Flora Editor 本地服务",
        version="2.0",
        docs_url=None,
        redoc_url=None,
        lifespan=_lifespan,
    )
    app.state.settings = settings
    app.state.session_factory = make_session_factory(engine)
    app.state.llm_transport = None  # 测试可注入假传输

    # 桌面端与后端同源（127.0.0.1），仅放行本机回环调试
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1", "http://localhost"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def _local_security_headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": "2.0"}

    for router in (
        templates.router,
        catalog.router,
        generation.router,
        style.router,
        corpora.router,
        projects.router,
        insights.router,
        export.router,
    ):
        app.include_router(router, prefix="/api")
    return app


def main() -> None:  # pragma: no cover - 开发模式独立启动入口
    import uvicorn

    settings = get_settings()
    port = settings.port or 5100
    uvicorn.run(create_app(), host=settings.host, port=port, log_level="warning")


if __name__ == "__main__":  # pragma: no cover
    main()
