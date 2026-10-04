"""风格卡路由：从范例模板本地提取结构化风格卡与参考片段。"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

from fastapi import APIRouter, HTTPException
from sqlalchemy.orm import Session

from backend.api.deps import SessionDep
from backend.db.entities import Template
from backend.db.entities.template import StyleCard
from backend.services.corpus.chunker import TextChunker
from backend.services.style_engine.features import FEATURE_VERSION, StyleAnalyzer

router = APIRouter(prefix="/style-cards", tags=["style"])


def _analyze_template(content: str) -> dict:
    """本地确定性分析：整体指标 + 分场景参考片段。"""
    analyzer = StyleAnalyzer()
    overall = analyzer.analyze(content)
    chunks = TextChunker(target_chars=600, min_chars=150).chunk(content)
    scenes = sorted({chunk.scene for chunk in chunks})
    excerpts = [
        {"scene": chunk.scene, "pace": chunk.pace, "dialogue_ratio": chunk.dialogue_ratio, "content": chunk.content}
        for chunk in chunks[:8]
    ]
    card = {
        "feature_version": FEATURE_VERSION,
        "char_count": len(content),
        "avg_sentence_len": overall.get("rhythm.sentence_len_mean", 0),
        "avg_para_len": overall.get("rhythm.para_len_mean", 0),
        "dialogue_ratio": overall.get("dialogue.ratio", 0),
        "punctuation_profile": {
            key.split(".", 1)[1]: value
            for key, value in overall.items()
            if key.startswith("punct.")
        },
        "scenes": scenes,
    }
    return card, excerpts  # type: ignore[return-value]


@router.post("/{template_id}", status_code=201)
def analyze_style_card(template_id: int, session: Session = SessionDep) -> dict:
    template = session.get(Template, template_id)
    if template is None:
        raise HTTPException(status_code=404, detail="模板不存在。")
    if template.category != "example":
        raise HTTPException(status_code=400, detail="只有范例文章模板可以生成风格卡。")
    if not template.content.strip():
        raise HTTPException(status_code=400, detail="范例内容为空，无法分析。")

    card, excerpts = _analyze_template(template.content)
    source_hash = hashlib.sha256(template.content.encode("utf-8")).hexdigest()

    style_card = session.query(StyleCard).filter(StyleCard.template_id == template_id).first()
    if style_card is None:
        style_card = StyleCard(template_id=template_id)
        session.add(style_card)
    style_card.source_hash = source_hash
    style_card.feature_version = FEATURE_VERSION
    style_card.card_json = json.dumps(card, ensure_ascii=False)
    style_card.excerpts_json = json.dumps(excerpts, ensure_ascii=False)
    style_card.status = "ready"
    style_card.error_message = ""
    session.flush()
    return _serialize(style_card, template.content)


@router.get("/{template_id}")
def get_style_card(template_id: int, session: Session = SessionDep) -> dict:
    style_card = session.query(StyleCard).filter(StyleCard.template_id == template_id).first()
    if style_card is None:
        raise HTTPException(status_code=404, detail="该模板尚未生成风格卡。")
    return _serialize(style_card, "")


def _serialize(style_card: StyleCard, current_content: str) -> dict:
    source_hash = style_card.source_hash
    is_stale = bool(
        current_content
        and source_hash != hashlib.sha256(current_content.encode("utf-8")).hexdigest()
    )
    return {
        "id": style_card.id,
        "template_id": style_card.template_id,
        "card": json.loads(style_card.card_json or "{}"),
        "excerpts": json.loads(style_card.excerpts_json or "[]"),
        "status": style_card.status,
        "error": style_card.error_message,
        "is_stale": is_stale,
        "updated_at": (
            style_card.updated_at.isoformat()
            if isinstance(style_card.updated_at, dt.datetime)
            else None
        ),
    }
