"""章节摘要服务：预算受控的 LLM 概要生成。

长章节超出模型上下文时自动分块：先逐块摘要，再汇总成最终梗概。
分块与预算判断复用 generation/budget.py 的 BudgetPlanner。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from backend.db.entities import Chapter
from backend.services.generation.budget import BudgetPlanner, estimate_tokens
from backend.services.generation.llm.base import (
    ChatClient,
    ChatMessage,
    CompletionRequest,
    LLMError,
)
from backend.settings import CHAPTER_SUMMARY_PROMPT, Settings, get_settings

# 单块摘要的额外指令开销（token 估算余量）
CHUNK_INSTRUCTION_RESERVE = 256


@dataclass
class SummaryResult:
    synopsis: str
    chunked: bool
    chunk_count: int
    budget_reports: list[dict] = field(default_factory=list)


class SummaryError(Exception):
    """摘要生成的业务错误（章节不存在、无正文等）。"""


def _split_by_tokens(text: str, limit: int) -> list[str]:
    """按段落贪心分块，保证每块估算 token 不超过 limit。"""
    if limit <= 0:
        return [text]
    paragraphs = [p for p in text.split("\n") if p.strip()]
    if not paragraphs:
        return [text] if text.strip() else []
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for paragraph in paragraphs:
        tokens = estimate_tokens(paragraph)
        if current and current_tokens + tokens > limit:
            chunks.append("\n".join(current))
            current, current_tokens = [], 0
        current.append(paragraph)
        current_tokens += tokens
    if current:
        chunks.append("\n".join(current))
    return chunks


class ChapterSummaryService:
    def __init__(self, transport=None, settings: Settings | None = None):
        self.transport = transport
        self.settings = settings or get_settings()
        self.planner = BudgetPlanner(self.settings)

    def summarize(
        self,
        session: Session,
        chapter_id: int,
        provider_id: str,
        model_id: str,
        api_key: str,
        max_tokens: int = 0,
        save: bool = True,
        max_chunk_tokens: int = 0,
    ) -> SummaryResult:
        """生成章节梗概；save=True 时写回 chapter.synopsis。"""
        chapter = session.get(Chapter, chapter_id)
        if chapter is None:
            raise SummaryError("章节不存在。")
        content = (chapter.current_version.content or "") if chapter.current_version else ""
        if not content.strip():
            raise SummaryError("章节还没有正文，无法生成摘要。")

        client = ChatClient(provider_id, api_key, transport=self.transport, settings=self.settings)
        budget_reports: list[dict] = []

        full_prompt = f"{CHAPTER_SUMMARY_PROMPT}\n\n<chapter>\n{content}\n</chapter>"
        budget = self.planner.evaluate(
            "summary", full_prompt, provider_id, model_id, max_tokens=max_tokens
        )
        budget_reports.append(budget.__dict__)

        if budget.status != "over":
            synopsis = self._complete(client, model_id, full_prompt, max_tokens)
            return self._finish(session, chapter, synopsis, False, 1, budget_reports, save)

        # 超预算：按可用空间分块，逐块摘要后汇总
        instruction_tokens = estimate_tokens(CHAPTER_SUMMARY_PROMPT) + CHUNK_INSTRUCTION_RESERVE
        chunk_limit = max_chunk_tokens or max(0, budget.usable_tokens - instruction_tokens)
        if chunk_limit <= 0:
            raise SummaryError("模型可用上下文过小，无法分块摘要。")
        chunks = _split_by_tokens(content, chunk_limit)
        partials: list[str] = []
        for index, chunk in enumerate(chunks, start=1):
            chunk_prompt = (
                f"{CHAPTER_SUMMARY_PROMPT}\n\n"
                f"（这是章节的第 {index}/{len(chunks)} 部分，请只概述这部分内容，100 字以内。）\n\n"
                f"<chapter_part>\n{chunk}\n</chapter_part>"
            )
            chunk_budget = self.planner.evaluate(
                f"summary_chunk_{index}", chunk_prompt, provider_id, model_id, max_tokens=max_tokens
            )
            budget_reports.append(chunk_budget.__dict__)
            partials.append(self._complete(client, model_id, chunk_prompt, max_tokens))

        merge_prompt = (
            f"{CHAPTER_SUMMARY_PROMPT}\n\n"
            "下面是同一章节各部分的分段梗概，请合并为一段完整梗概：\n"
            + "\n".join(f"【第 {i + 1} 部分】{p}" for i, p in enumerate(partials))
        )
        merge_budget = self.planner.evaluate(
            "summary_merge", merge_prompt, provider_id, model_id, max_tokens=max_tokens
        )
        budget_reports.append(merge_budget.__dict__)
        synopsis = self._complete(client, model_id, merge_prompt, max_tokens)
        return self._finish(session, chapter, synopsis, True, len(chunks), budget_reports, save)

    def _complete(self, client: ChatClient, model_id: str, prompt: str, max_tokens: int) -> str:
        request = CompletionRequest(
            messages=[ChatMessage("system", "你是一位严谨的中文编辑。"), ChatMessage("user", prompt)],
            model=model_id,
            max_tokens=max_tokens,
        )
        result = client.complete(request)
        if not result.text.strip():
            raise LLMError("模型未返回摘要内容。")
        return result.text.strip()

    def _finish(
        self,
        session: Session,
        chapter: Chapter,
        synopsis: str,
        chunked: bool,
        chunk_count: int,
        budget_reports: list[dict],
        save: bool,
    ) -> SummaryResult:
        if save:
            chapter.synopsis = synopsis
            session.flush()
        return SummaryResult(
            synopsis=synopsis,
            chunked=chunked,
            chunk_count=chunk_count,
            budget_reports=budget_reports,
        )
