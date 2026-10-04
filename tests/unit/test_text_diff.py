"""中文文本差异。"""
from __future__ import annotations

from backend.services.style_engine.diff import char_segments, diff_texts, diff_texts_rich


def test_identical_text_single_equal_hunk():
    old = "第一段。\n\n第二段。"
    hunks = diff_texts(old, old)
    assert len(hunks) == 1
    assert hunks[0].kind == "equal"


def test_insert_and_delete_detected():
    old = "保留段。\n\n删除段。"
    new = "保留段。\n\n新增段。\n\n再新增段。"
    hunks = diff_texts(old, new)
    kinds = {h.kind for h in hunks}
    assert "insert" in kinds
    assert "equal" in kinds


def test_replaced_paragraph_marked():
    old = "原来的句子写得平静而克制。"
    new = "改写之后的句子节奏变得急促起来。"
    hunks = diff_texts(old, new)
    assert hunks[0].kind == "replace"
    assert hunks[0].old_text == old


def test_crlf_normalized():
    hunks = diff_texts("同一段。\r\n\r\n另一段。", "同一段。\n\n另一段。")
    assert all(h.kind == "equal" for h in hunks)


def test_empty_inputs():
    assert diff_texts("", "新增。")[0].kind == "insert"
    assert diff_texts("删除。", "")[0].kind == "delete"


def test_char_segments_reconstruct_texts():
    old, new = "他静静地走向灯塔。", "他慢慢地走向港口。"
    segments = char_segments(old, new)
    assert all(kind in ("equal", "insert", "delete") for kind, _ in segments)
    # equal+delete 段拼接应还原旧文，equal+insert 段还原新文
    assert "".join(t for k, t in segments if k in ("equal", "delete")) == old
    assert "".join(t for k, t in segments if k in ("equal", "insert")) == new


def test_diff_texts_rich_replace_hunk_is_plain():
    old, new = "原来的句子写得平静而克制。", "改写之后的句子节奏变得急促起来。"
    hunks = diff_texts_rich(old, new)
    assert hunks[0].kind == "replace"
    assert hunks[0].old_text == old
    assert hunks[0].new_text == new  # 纯文本，无 [kind] 标记
    assert hunks[0].segments
    assert "".join(t for k, t in hunks[0].segments if k != "delete") == new
    assert "".join(t for k, t in hunks[0].segments if k != "insert") == old


def test_diff_texts_rich_insert_delete_no_segments():
    hunks = diff_texts_rich("旧文。", "旧文。\n\n新增段。")
    insert_hunk = next(h for h in hunks if h.kind == "insert")
    assert insert_hunk.segments is None
    assert insert_hunk.new_text == "新增段。"
    delete_hunks = diff_texts_rich("旧文。\n\n删除段。", "旧文。")
    assert any(h.kind == "delete" and h.segments is None for h in delete_hunks)
