"""文风语料路由：创建、上传导入、重建索引与检索预览。"""
from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import SessionDep
from backend.db.entities import Corpus, CorpusChunk, StyleFeature, StyleSignature
from backend.services.corpus.chunker import TextChunker
from backend.services.corpus.importer import DocumentImportError, read_document
from backend.services.corpus.indexer import CorpusIndexer
from backend.services.style_engine.features import StyleAnalyzer
from backend.services.style_engine.retrieval import CandidateChunk, StyleRetriever
from backend.settings import get_settings

router = APIRouter(prefix="/corpora", tags=["corpora"])


class CorpusIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""


class RetrieveIn(BaseModel):
    query_text: str = Field(min_length=1)
    scene: str = ""
    limit: int = 5


def _serialize(corpus: Corpus) -> dict:
    return {
        "id": corpus.id,
        "name": corpus.name,
        "description": corpus.description,
        "total_chars": corpus.total_chars,
        "chunk_count": corpus.chunk_count,
        "index_status": corpus.index_status,
        "created_at": corpus.created_at.isoformat() if corpus.created_at else None,
    }


@router.get("")
def list_corpora(session: Session = SessionDep) -> list[dict]:
    return [_serialize(c) for c in session.scalars(select(Corpus)).all()]


@router.post("", status_code=201)
def create_corpus(payload: CorpusIn, session: Session = SessionDep) -> dict:
    corpus = Corpus(name=payload.name.strip(), description=payload.description)
    session.add(corpus)
    session.flush()
    return _serialize(corpus)


@router.delete("/{corpus_id}")
def delete_corpus(corpus_id: int, session: Session = SessionDep) -> dict:
    corpus = session.get(Corpus, corpus_id)
    if corpus is None:
        raise HTTPException(status_code=404, detail="语料库不存在。")
    session.delete(corpus)
    session.flush()
    return {"deleted": True}


@router.post("/{corpus_id}/documents")
async def upload_document(
    corpus_id: int, file: UploadFile, session: Session = SessionDep
) -> dict:
    corpus = session.get(Corpus, corpus_id)
    if corpus is None:
        raise HTTPException(status_code=404, detail="语料库不存在。")

    data = await file.read()
    settings = get_settings()
    try:
        document = read_document(file.filename or "upload.txt", data)
    except DocumentImportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    chunker = TextChunker(target_chars=settings.corpus_target_chunk_chars)
    drafts = chunker.chunk(document.text)
    if not drafts:
        raise HTTPException(status_code=400, detail="文档中没有可用正文。")
    if corpus.chunk_count + len(drafts) > settings.corpus_max_chunks:
        raise HTTPException(
            status_code=400,
            detail=f"超出单库 {settings.corpus_max_chunks} 片段上限，请减少导入量。",
        )

    for draft in drafts:
        session.add(
            CorpusChunk(
                corpus_id=corpus.id,
                article_key=document.article_key,
                source_order=corpus.chunk_count + draft.source_order,
                content=draft.content,
                content_hash=draft.content_hash,
                char_count=draft.char_count,
                scene=draft.scene,
                pace=draft.pace,
                dialogue_ratio=draft.dialogue_ratio,
            )
        )
    corpus.chunk_count += len(drafts)
    corpus.total_chars += len(document.text)
    corpus.index_status = "imported"
    session.flush()
    return {
        "imported_chunks": len(drafts),
        "total_chars": len(document.text),
        "chunk_count": corpus.chunk_count,
        "index_status": corpus.index_status,
    }


@router.post("/{corpus_id}/index")
def index_corpus(corpus_id: int, session: Session = SessionDep) -> dict:
    if session.get(Corpus, corpus_id) is None:
        raise HTTPException(status_code=404, detail="语料库不存在。")
    indexer = CorpusIndexer(session)
    try:
        count = indexer.index(corpus_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"indexed_chunks": count, "index_status": session.get(Corpus, corpus_id).index_status}


@router.post("/{corpus_id}/retrieve")
def retrieve(corpus_id: int, payload: RetrieveIn, session: Session = SessionDep) -> dict:
    if session.get(Corpus, corpus_id) is None:
        raise HTTPException(status_code=404, detail="语料库不存在。")
    chunks = session.scalars(
        select(CorpusChunk).where(CorpusChunk.corpus_id == corpus_id)
    ).all()
    candidates = []
    for chunk in chunks:
        feature = session.get(StyleFeature, chunk.id)
        signature = session.get(StyleSignature, chunk.id)
        if feature is None or signature is None:
            continue
        candidates.append(
            CandidateChunk(
                chunk_id=chunk.id,
                content=chunk.content,
                scene=chunk.scene,
                metrics=json.loads(feature.metrics_json or "{}"),
                sketch=tuple(json.loads(signature.sketch_json or "[]")),
                is_enabled=chunk.is_enabled,
            )
        )
    if not candidates:
        raise HTTPException(status_code=400, detail="语料尚未建立索引，请先执行索引。")

    retriever = StyleRetriever(result_count=payload.limit)
    results = retriever.retrieve(
        payload.query_text,
        candidates,
        query_scene=payload.scene or "",
        query_metrics=StyleAnalyzer().analyze(payload.query_text),
    )
    return {
        "results": [
            {
                "chunk_id": r.chunk_id,
                "content": r.content,
                "score": r.score,
                "style_score": r.style_score,
                "overlap": r.overlap,
                "scene": r.scene,
                "reasons": r.reasons,
            }
            for r in results
        ]
    }
