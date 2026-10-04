"""文风语料：文档导入、切片与索引。"""
from backend.services.corpus.chunker import ChunkDraft, TextChunker
from backend.services.corpus.importer import ExtractedDocument, read_document

__all__ = ["ChunkDraft", "ExtractedDocument", "TextChunker", "read_document"]
