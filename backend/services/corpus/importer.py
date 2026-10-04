"""参考文本文档导入：TXT / DOCX（可选拓展），统一输出纯文本。"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@dataclass
class ExtractedDocument:
    text: str
    article_key: str  # 同一文件的所有切片共享此边界键
    source_name: str


class DocumentImportError(Exception):
    pass


def read_document(filename: str, data: bytes) -> ExtractedDocument:
    """从文件字节提取纯文本；超过大小上限直接拒绝。"""
    if len(data) > MAX_UPLOAD_BYTES:
        raise DocumentImportError("文件超过 20MB 上限，请拆分后再导入。")
    key = hashlib.sha256(data).hexdigest()[:16]
    name = filename.lower()

    if name.endswith(".txt") or name.endswith(".md"):
        return ExtractedDocument(text=_decode_text(data), article_key=key, source_name=filename)
    if name.endswith(".docx"):
        return ExtractedDocument(text=_read_docx(data), article_key=key, source_name=filename)
    if name.endswith(".doc"):
        return ExtractedDocument(text=_read_legacy_doc(data), article_key=key, source_name=filename)
    raise DocumentImportError("暂不支持该格式，请使用 TXT 或 DOCX。")


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8", "gb18030", "utf-16"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentImportError("无法识别文件编码，请另存为 UTF-8 文本。")


def _read_docx(data: bytes) -> str:
    try:
        import io

        from docx import Document  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DocumentImportError(
            "当前安装缺少 DOCX 解析组件；可先另存为 TXT 再导入。"
        ) from exc
    document = Document(io.BytesIO(data))
    paragraphs = [p.text for p in document.paragraphs if p.text and p.text.strip()]
    if not paragraphs:
        raise DocumentImportError("文档中没有可用的正文段落。")
    return "\n\n".join(paragraphs)


def _read_legacy_doc(data: bytes) -> str:
    """旧版二进制 DOC 的尽力提取；失败时引导用户转换格式。"""
    try:
        import olefile  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DocumentImportError(
            "旧版 DOC 需要额外组件支持；建议先另存为 DOCX 或 TXT。"
        ) from exc
    try:
        with olefile.OleFileIO(data) as ole:
            if not ole.exists("WordDocument"):
                raise DocumentImportError("这不是有效的 Word 文档。")
            stream = ole.openstream("1Table") if ole.exists("1Table") else ole.openstream("0Table")
            raw = stream.read()
    except DocumentImportError:
        raise
    except Exception as exc:
        raise DocumentImportError("读取旧版 DOC 失败，建议先另存为 DOCX 或 TXT。") from exc
    # 尽力解码 UTF-16 片段，过滤不可打印内容
    try:
        decoded = raw.decode("utf-16-le", errors="ignore")
    except Exception as exc:  # pragma: no cover - 解码异常极端少见
        raise DocumentImportError("读取旧版 DOC 失败，建议先另存为 DOCX 或 TXT。") from exc
    cleaned = "".join(ch if not ch.isprintable() or ch == "\n" else ch for ch in decoded)
    cleaned = "".join(ch for ch in cleaned if ch == "\n" or ch.isprintable())
    text = cleaned.strip()
    if len(text) < 50:
        raise DocumentImportError("旧版 DOC 提取结果过少，建议先另存为 DOCX 或 TXT。")
    return text
