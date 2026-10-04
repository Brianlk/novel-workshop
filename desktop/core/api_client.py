"""本地 API 客户端：对桌面视图暴露领域方法。"""
from __future__ import annotations

from pathlib import Path

import httpx


class ApiError(Exception):
    """后端返回的错误（detail 透传给界面提示）。"""


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 180.0):
        self._http = httpx.Client(base_url=base_url, timeout=timeout)

    def _request(self, method: str, path: str, **kwargs) -> object:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(f"本地服务连接失败：{exc}") from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ApiError(str(detail))
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    # ---- 基础 ----
    def health(self) -> dict:
        return self._request("GET", "/api/health")

    # ---- 目录与模板 ----
    def list_providers(self) -> list[dict]:
        return self._request("GET", "/api/providers")

    def list_categories(self) -> list[dict]:
        return self._request("GET", "/api/categories")

    def list_templates(self, category: str | None = None) -> list[dict]:
        params = {"category": category} if category else None
        return self._request("GET", "/api/templates", params=params)

    def create_template(self, payload: dict) -> dict:
        return self._request("POST", "/api/templates", json=payload)

    def update_template(self, template_id: int, changes: dict) -> dict:
        return self._request("PATCH", f"/api/templates/{template_id}", json=changes)

    def delete_template(self, template_id: int) -> dict:
        return self._request("DELETE", f"/api/templates/{template_id}")

    # ---- 风格卡 ----
    def analyze_style_card(self, template_id: int) -> dict:
        return self._request("POST", f"/api/style-cards/{template_id}")

    def get_style_card(self, template_id: int) -> dict:
        return self._request("GET", f"/api/style-cards/{template_id}")

    # ---- 生成 ----
    def preview_budget(self, payload: dict) -> dict:
        return self._request("POST", "/api/generation/preview-budget", json=payload)

    def run_generation(self, payload: dict) -> dict:
        return self._request("POST", "/api/generation/run", json=payload)

    def list_records(self, limit: int = 50) -> list[dict]:
        return self._request("GET", "/api/generation/records", params={"limit": limit})

    def get_record(self, record_id: int) -> dict:
        return self._request("GET", f"/api/generation/records/{record_id}")

    # ---- 语料 ----
    def list_corpora(self) -> list[dict]:
        return self._request("GET", "/api/corpora")

    def create_corpus(self, name: str, description: str = "") -> dict:
        return self._request("POST", "/api/corpora", json={"name": name, "description": description})

    def delete_corpus(self, corpus_id: int) -> dict:
        return self._request("DELETE", f"/api/corpora/{corpus_id}")

    def upload_document(self, corpus_id: int, path: str | Path) -> dict:
        path = Path(path)
        with open(path, "rb") as handle:
            return self._request(
                "POST",
                f"/api/corpora/{corpus_id}/documents",
                files={"file": (path.name, handle.read())},
            )

    def index_corpus(self, corpus_id: int) -> dict:
        return self._request("POST", f"/api/corpora/{corpus_id}/index")

    def retrieve(self, corpus_id: int, query_text: str, limit: int = 5) -> dict:
        return self._request(
            "POST",
            f"/api/corpora/{corpus_id}/retrieve",
            json={"query_text": query_text, "limit": limit},
        )

    # ---- 项目与章节 ----
    def list_projects(self) -> list[dict]:
        return self._request("GET", "/api/projects")

    def project_overview(self, project_id: int) -> dict:
        return self._request("GET", f"/api/projects/{project_id}/overview")

    def create_project(self, name: str, summary: str = "") -> dict:
        return self._request("POST", "/api/projects", json={"name": name, "summary": summary})

    def create_chapter(self, payload: dict) -> dict:
        return self._request("POST", "/api/chapters", json=payload)

    def delete_chapter(self, chapter_id: int) -> dict:
        return self._request("DELETE", f"/api/chapters/{chapter_id}")

    def list_versions(self, chapter_id: int) -> list[dict]:
        return self._request("GET", f"/api/chapters/{chapter_id}/versions")

    def get_version(self, chapter_id: int, version_id: int) -> dict:
        return self._request("GET", f"/api/chapters/{chapter_id}/versions/{version_id}")

    def save_version(self, chapter_id: int, content: str, label: str = "", source: str = "manual") -> dict:
        return self._request(
            "POST",
            f"/api/chapters/{chapter_id}/versions",
            json={"content": content, "label": label, "source": source},
        )

    def update_chapter(self, chapter_id: int, changes: dict) -> dict:
        return self._request("PATCH", f"/api/chapters/{chapter_id}", json=changes)

    def diff_versions(self, chapter_id: int, left_id: int, right_id: int) -> dict:
        return self._request(
            "GET", f"/api/chapters/{chapter_id}/versions/{left_id}/diff/{right_id}"
        )

    # ---- 导出 ----
    def export_markdown(self, project_id: int) -> dict:
        return self._request("GET", f"/api/export/projects/{project_id}/markdown")

    def export_epub(self, project_id: int) -> bytes:
        """EPUB 为二进制响应，单独走原始请求。"""
        try:
            response = self._http.get(f"/api/export/projects/{project_id}/epub")
        except httpx.HTTPError as exc:
            raise ApiError(f"本地服务连接失败：{exc}") from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ApiError(str(detail))
        return response.content

    # ---- 写作洞察：看板 / 摘要 / 关系图谱 ----
    def project_progress(self, project_id: int) -> dict:
        return self._request("GET", f"/api/insights/projects/{project_id}/progress")

    def summarize_chapter(self, chapter_id: int, payload: dict) -> dict:
        return self._request("POST", f"/api/insights/chapters/{chapter_id}/summary", json=payload)

    def extract_relations(self, project_id: int, payload: dict) -> dict:
        return self._request(
            "POST", f"/api/insights/projects/{project_id}/extract-relations", json=payload
        )
