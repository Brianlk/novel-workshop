"""角色关系抽取服务：从章节正文抽取角色与关系并合并入库。

- 输入超预算时按章节粒度截断（保留排序靠前的章节），并在 warnings 说明；
- 抽取结果与既有角色按「名字或别名」精确匹配，未匹配的新建角色；
- 关系按 (source, target, kind) 去重，引用未知角色的关系跳过。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from backend.db.entities import Chapter, Character, CharacterRelation, Project
from backend.services.generation.budget import BudgetPlanner
from backend.services.generation.llm.base import (
    ChatClient,
    ChatMessage,
    CompletionRequest,
    LLMError,
)
from backend.settings import RELATION_EXTRACTION_PROMPT, Settings, get_settings

KNOWN_ROLES = ("protagonist", "antagonist", "supporting", "minor")


class RelationExtractionError(Exception):
    """关系抽取的业务错误（项目不存在、无正文、模型输出不合法等）。"""


@dataclass
class ExtractionOutcome:
    characters_created: int = 0
    characters_matched: int = 0
    relations_created: int = 0
    relations_skipped: int = 0
    chapters_used: list[int] = field(default_factory=list)
    chapters_dropped: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "characters_created": self.characters_created,
            "characters_matched": self.characters_matched,
            "relations_created": self.relations_created,
            "relations_skipped": self.relations_skipped,
            "chapters_used": self.chapters_used,
            "chapters_dropped": self.chapters_dropped,
            "warnings": self.warnings,
        }


def _parse_model_json(text: str) -> dict:
    """解析模型输出：剥掉代码块围栏，截取首尾大括号之间的 JSON。"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise RelationExtractionError("模型输出中没有找到 JSON。")
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise RelationExtractionError(f"模型输出的 JSON 无法解析：{exc}") from exc
    if not isinstance(data, dict):
        raise RelationExtractionError("模型输出的 JSON 结构不正确。")
    return data


def _alias_set(character: Character) -> set[str]:
    try:
        aliases = json.loads(character.aliases or "[]")
    except json.JSONDecodeError:
        aliases = []
    names = {character.name}
    names.update(a for a in aliases if isinstance(a, str) and a.strip())
    return names


class RelationExtractionService:
    def __init__(self, transport=None, settings: Settings | None = None):
        self.transport = transport
        self.settings = settings or get_settings()
        self.planner = BudgetPlanner(self.settings)

    def extract(
        self,
        session: Session,
        project_id: int,
        provider_id: str,
        model_id: str,
        api_key: str,
        chapter_ids: list[int] | None = None,
        max_tokens: int = 0,
    ) -> ExtractionOutcome:
        """抽取角色与关系并合并入库；chapter_ids 为空时取全部有正文的章节。"""
        project = session.get(Project, project_id)
        if project is None:
            raise RelationExtractionError("项目不存在。")

        chapters = list(project.chapters)
        if chapter_ids:
            wanted = set(chapter_ids)
            unknown = wanted - {c.id for c in chapters}
            if unknown:
                raise RelationExtractionError(f"章节不属于该项目：{sorted(unknown)}")
            chapters = [c for c in chapters if c.id in wanted]

        outcome = ExtractionOutcome()
        texts: list[tuple[Chapter, str]] = []
        for chapter in chapters:
            content = (chapter.current_version.content or "") if chapter.current_version else ""
            if content.strip():
                texts.append((chapter, content))
            else:
                outcome.chapters_dropped.append(chapter.id)
        if not texts:
            raise RelationExtractionError("所选章节都没有正文，无法抽取。")

        prompt, used, dropped = self._build_prompt(session, project_id, texts, provider_id, model_id, max_tokens)
        outcome.chapters_used = [c.id for c, _ in used]
        outcome.chapters_dropped.extend(c.id for c in dropped)
        if dropped:
            outcome.warnings.append(
                f"正文超出模型上下文，已跳过章节：{[c.title for c in dropped]}"
            )

        client = ChatClient(provider_id, api_key, transport=self.transport, settings=self.settings)
        request = CompletionRequest(
            messages=[
                ChatMessage("system", "你是一位严谨的中文编辑，只输出 JSON。"),
                ChatMessage("user", prompt),
            ],
            model=model_id,
            max_tokens=max_tokens,
        )
        result = client.complete(request)
        if not result.text.strip():
            raise LLMError("模型未返回抽取结果。")

        data = _parse_model_json(result.text)
        self._merge(session, project_id, data, outcome)
        session.flush()
        return outcome

    def _build_prompt(
        self,
        session: Session,
        project_id: int,
        texts: list[tuple[Chapter, str]],
        provider_id: str,
        model_id: str,
        max_tokens: int,
    ) -> tuple[str, list[tuple[Chapter, str]], list[Chapter]]:
        """组装提示词；超预算时从末尾丢弃章节直到放得下。"""
        existing = session.query(Character).filter(Character.project_id == project_id).all()
        known_names = "、".join(c.name for c in existing) or "（暂无）"

        def assemble(items: list[tuple[Chapter, str]]) -> str:
            body = "\n\n".join(
                f"<chapter title=\"{chapter.title}\">\n{content}\n</chapter>"
                for chapter, content in items
            )
            return (
                f"{RELATION_EXTRACTION_PROMPT}\n\n"
                f"已有角色名单（同名请直接复用）：{known_names}\n\n"
                f"{body}"
            )

        prompt = assemble(texts)
        budget = self.planner.evaluate(
            "relation_extraction", prompt, provider_id, model_id, max_tokens=max_tokens
        )
        kept, dropped = list(texts), []
        while budget.status == "over" and len(kept) > 1:
            dropped.append(kept.pop()[0])
            prompt = assemble(kept)
            budget = self.planner.evaluate(
                "relation_extraction", prompt, provider_id, model_id, max_tokens=max_tokens
            )
        return prompt, kept, dropped

    def _merge(self, session: Session, project_id: int, data: dict, outcome: ExtractionOutcome) -> None:
        existing = session.query(Character).filter(Character.project_id == project_id).all()
        by_name: dict[str, Character] = {}
        for character in existing:
            for name in _alias_set(character):
                by_name[name] = character

        valid_ids: set[int] = set()
        for item in data.get("characters") or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            matched = by_name.get(name)
            if matched is not None:
                valid_ids.add(matched.id)
                outcome.characters_matched += 1
                continue
            aliases = [
                str(a).strip()
                for a in (item.get("aliases") or [])
                if isinstance(a, str) and a.strip() and a.strip() != name
            ]
            role = str(item.get("role", "")).strip()
            if role not in KNOWN_ROLES:
                role = "supporting"
            character = Character(
                project_id=project_id,
                name=name,
                aliases=json.dumps(aliases, ensure_ascii=False),
                role=role,
                profile=str(item.get("profile", "")).strip(),
            )
            session.add(character)
            session.flush()
            valid_ids.add(character.id)
            by_name[name] = character
            for alias in aliases:
                by_name[alias] = character
            outcome.characters_created += 1

        existing_pairs = {
            (r.source_id, r.target_id, r.kind)
            for r in session.query(CharacterRelation)
            .filter(CharacterRelation.project_id == project_id)
            .all()
        }
        for item in data.get("relations") or []:
            if not isinstance(item, dict):
                continue
            source = by_name.get(str(item.get("source", "")).strip())
            target = by_name.get(str(item.get("target", "")).strip())
            if source is None or target is None:
                outcome.warnings.append(
                    f"关系引用了未知角色，已跳过：{item.get('source')} → {item.get('target')}"
                )
                outcome.relations_skipped += 1
                continue
            if source.id == target.id:
                outcome.relations_skipped += 1
                continue
            kind = str(item.get("kind", "")).strip() or "associated"
            key = (source.id, target.id, kind)
            if key in existing_pairs:
                outcome.relations_skipped += 1
                continue
            session.add(
                CharacterRelation(
                    project_id=project_id,
                    source_id=source.id,
                    target_id=target.id,
                    kind=kind,
                    description=str(item.get("description", "")).strip(),
                )
            )
            existing_pairs.add(key)
            outcome.relations_created += 1
