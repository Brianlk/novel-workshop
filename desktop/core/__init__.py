"""桌面核心：后端桥接与 API 客户端。"""
from desktop.core.api_client import ApiClient, ApiError
from desktop.core.backend_bridge import BackendService, find_free_port, wait_for_backend

__all__ = ["ApiClient", "ApiError", "BackendService", "find_free_port", "wait_for_backend"]
