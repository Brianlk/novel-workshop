"""Style RAG：把检索命中的片段组装为受约束的风格参考指令。"""
from __future__ import annotations

from backend.services.style_engine.retrieval import RetrievedChunk
from backend.settings import STYLE_REWRITE_PROMPT

_REFERENCE_LIMIT = 5


def build_style_reference_instruction(references: list[RetrievedChunk]) -> str:
    """构造二次改写指令；无可用片段时返回空串表示跳过。"""
    fragments = [r.content.strip() for r in references if r.content.strip()][:_REFERENCE_LIMIT]
    if not fragments:
        return ""
    blocks = "\n\n".join(
        f"【参考片段 {index}】\n{text}" for index, text in enumerate(fragments, start=1)
    )
    return (
        f"{STYLE_REWRITE_PROMPT}\n\n"
        "<style_references>\n"
        f"{blocks}\n"
        "</style_references>\n\n"
        "直接输出改写后的全文，不要解释修改过程。"
    )
