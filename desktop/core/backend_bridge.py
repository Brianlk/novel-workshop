"""后端桥接：进程内启动 FastAPI（uvicorn 运行于 QThread）。"""
from __future__ import annotations

import socket
import time

import httpx
from PySide6.QtCore import QThread, Signal


def find_free_port() -> int:
    """让系统分配一个空闲回环端口。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_backend(base_url: str, timeout: float = 30.0) -> bool:
    """轮询健康检查，等待服务就绪。"""
    deadline = time.monotonic() + timeout
    with httpx.Client() as client:
        while time.monotonic() < deadline:
            try:
                if client.get(f"{base_url}/api/health", timeout=1.0).status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
    return False


class BackendService(QThread):
    """在独立线程运行本地 ASGI 服务；单进程架构，退出即回收。"""

    failed = Signal(str)

    def __init__(self, port: int, parent=None):
        super().__init__(parent)
        self.port = port
        self._server = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def run(self) -> None:  # pragma: no cover - 线程入口，测试不直接执行
        import uvicorn

        from backend.app_factory import create_app

        try:
            config = uvicorn.Config(
                create_app(), host="127.0.0.1", port=self.port, log_level="warning"
            )
            self._server = uvicorn.Server(config)
            self._server.run()
        except Exception as exc:  # noqa: BLE001 - 线程内异常只能经信号上报
            self.failed.emit(f"本地服务启动失败：{exc}")

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
