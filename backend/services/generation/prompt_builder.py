"""提示词组装：分段声明 + 固定顺序 + 预算驱动的降级裁剪。

裁剪优先级（先牺牲的在前）：范例文章 → 风格卡 → 更多约束 → 截断前文。
背景/人物/剧情/前后缀不参与自动裁剪。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from backend.services.generation.budget import estimate_tokens

SECTION_ORDER = {
    "system_prefix": 0,
    "background": 10,
    "character": 20,
    "plot": 30,
    "example": 40,
    "constraint": 50,
    "previous_article": 60,
    "style_card": 70,
    "suffix": 90,
}

SECTION_TITLES = {
    "background": "【背景设定】",
    "character": "【人物设定】",
    "plot": "【剧情设定/前情提要】",
    "example": "【范例文章/参考风格】",
    "constraint": "【写作约束】",
    "previous_article": "【前文】",
    "style_card": "【风格参考】",
}

# 裁剪顺序：kind -> 截断前文时保留的字符数（None 表示整段丢弃）
_TRIM_ORDER = ("example", "style_card", "constraint")
_PREVIOUS_ARTICLE_KEEP_CHARS = 4000
_TRUNCATION_MARK = "……（前文过长，已截断）……"


@dataclass
class PromptSegment:
    kind: str
    content: str
    title: str = ""
    droppable: bool = False


@dataclass
class BuiltPrompt:
    text: str
    estimated_tokens: int
    trimmed: list[str] = field(default_factory=list)


class PromptBuilder:
    def __init__(self, segments: list[PromptSegment], token_limit: int | None = None):
        self.segments = [s for s in segments if s.content and s.content.strip()]
        self.token_limit = token_limit

    def build(self) -> BuiltPrompt:
        active = list(self.segments)
        trimmed: list[str] = []

        def assemble(parts: list[PromptSegment]) -> str:
            ordered = sorted(parts, key=lambda s: SECTION_ORDER.get(s.kind, 99))
            blocks = []
            for segment in ordered:
                title = segment.title or SECTION_TITLES.get(segment.kind, "")
                if title:
                    blocks.append(f"{title}\n{segment.content.strip()}")
                else:
                    blocks.append(segment.content.strip())
            return "\n\n".join(blocks)

        text = assemble(active)
        if self.token_limit is None:
            return BuiltPrompt(text=text, estimated_tokens=estimate_tokens(text), trimmed=trimmed)

        while estimate_tokens(text) > self.token_limit:
            if self._drop_next(active, trimmed):
                pass
            elif self._truncate_previous(active, trimmed):
                pass
            else:
                break  # 无可裁剪内容，交由预算报告提示超限
            text = assemble(active)
        return BuiltPrompt(text=text, estimated_tokens=estimate_tokens(text), trimmed=trimmed)

    @staticmethod
    def _drop_next(active: list[PromptSegment], trimmed: list[str]) -> bool:
        for kind in _TRIM_ORDER:
            for index, segment in enumerate(active):
                if segment.kind == kind and kind != "previous_article":
                    trimmed.append(f"已省略：{segment.title or SECTION_TITLES.get(kind, kind)}")
                    active.pop(index)
                    return True
        return False

    @staticmethod
    def _truncate_previous(active: list[PromptSegment], trimmed: list[str]) -> bool:
        for segment in active:
            if (
                segment.kind == "previous_article"
                and not segment.content.startswith(_TRUNCATION_MARK)
                and len(segment.content) > _PREVIOUS_ARTICLE_KEEP_CHARS
            ):
                segment.content = (
                    f"{_TRUNCATION_MARK}\n" + segment.content[-_PREVIOUS_ARTICLE_KEEP_CHARS:]
                )
                trimmed.append("已截断：前文超长部分")
                return True
        return False
