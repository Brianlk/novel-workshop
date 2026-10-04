"""参考文档导入。"""
from __future__ import annotations

import pytest

from backend.services.corpus.importer import DocumentImportError, read_document


def test_txt_utf8_roundtrip():
    doc = read_document("sample.txt", "灯塔与雾。".encode("utf-8"))
    assert doc.text == "灯塔与雾。"
    assert len(doc.article_key) == 16


def test_txt_gb18030_fallback():
    doc = read_document("legacy.txt", "旧编码文本。".encode("gb18030"))
    assert doc.text == "旧编码文本。"


def test_same_file_bytes_share_article_key():
    data = "同一段内容。".encode("utf-8")
    a = read_document("a.txt", data)
    b = read_document("b.txt", data)
    assert a.article_key == b.article_key


def test_unsupported_format_rejected():
    with pytest.raises(DocumentImportError):
        read_document("file.pdf", b"%PDF-1.4")


def test_oversize_rejected():
    with pytest.raises(DocumentImportError):
        read_document("big.txt", b"x" * (20 * 1024 * 1024 + 1))


def test_undecodable_bytes_rejected():
    # 0xFF 非法于 UTF-8 与 GB18030；奇数长度让 UTF-16 报截断
    with pytest.raises(DocumentImportError):
        read_document("bad.txt", bytes([0xFF, 0x81, 0xFF]) * 33)
