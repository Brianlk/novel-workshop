"""语料切片与场景标注。"""
from __future__ import annotations

from backend.services.corpus.chunker import TextChunker


def _paragraphs(count: int, body: str) -> str:
    return "\n\n".join(body for _ in range(count))


def test_chunks_respect_target_size():
    text = _paragraphs(40, "夜里起了南风，雾被吹散了一些，灯塔的光第一次照到了海湾对岸的礁石上。")
    chunks = TextChunker(target_chars=400, min_chars=100).chunk(text)
    assert len(chunks) >= 2
    for chunk in chunks[:-1]:
        assert chunk.char_count >= 300
    assert sum(c.char_count for c in chunks) >= len(text) - 40  # 仅丢弃段落间空白


def test_small_tail_merges_into_last_group():
    text = _paragraphs(10, "他往前走了两步，又停下。" * 3) + "\n\n很短。"
    chunks = TextChunker(target_chars=200, min_chars=50).chunk(text)
    assert len(chunks) >= 1
    assert "很短。" in chunks[-1].content


def test_dialogue_scene_label():
    text = _paragraphs(30, "“你看见信了吗？”他问。\n\n“没有。”她摇头。")
    chunks = TextChunker(target_chars=600, min_chars=100).chunk(text)
    assert all(c.scene == "dialogue" for c in chunks)
    assert all(c.dialogue_ratio > 0.35 for c in chunks)


def test_long_paragraph_split_by_sentence():
    text = "一句很长的话到这里结束。这又是一句完整的话，继续往下写，句号在这里。" * 40
    chunks = TextChunker(target_chars=300, min_chars=100).chunk(text)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.char_count <= 800


def test_max_chunks_limit():
    text = _paragraphs(2000, "独立的一段短内容，凑够段落数量。")
    chunks = TextChunker(target_chars=100, min_chars=10, max_chunks=50).chunk(text)
    assert len(chunks) == 50


def test_content_hash_stable():
    text = _paragraphs(10, "内容稳定的段落，用来校验哈希。")
    first = TextChunker(target_chars=200).chunk(text)
    second = TextChunker(target_chars=200).chunk(text)
    assert [c.content_hash for c in first] == [c.content_hash for c in second]
