"""中文文本差异：先按段落对齐，再在替换段内做字符级比较。

供多版本对比与编辑器高亮使用。
"""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher


@dataclass
class DiffHunk:
    kind: str  # equal / replace / insert / delete
    old_text: str
    new_text: str
    # diff_texts_rich 中 replace 块携带的字符级差异段 [(kind, text)]；其余为 None
    segments: list[tuple[str, str]] | None = None


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]


def diff_texts(old: str, new: str) -> list[DiffHunk]:
    old_paras, new_paras = split_paragraphs(old), split_paragraphs(new)
    matcher = SequenceMatcher(None, old_paras, new_paras, autojunk=False)
    hunks: list[DiffHunk] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            hunks.append(DiffHunk("equal", "\n\n".join(old_paras[i1:i2]), "\n\n".join(new_paras[j1:j2])))
        elif tag == "replace":
            hunks.extend(_char_level_hunks(old_paras[i1:i2], new_paras[j1:j2]))
        elif tag == "delete":
            hunks.append(DiffHunk("delete", "\n\n".join(old_paras[i1:i2]), ""))
        elif tag == "insert":
            hunks.append(DiffHunk("insert", "", "\n\n".join(new_paras[j1:j2])))
    return hunks


def char_segments(old: str, new: str) -> list[tuple[str, str]]:
    """单段内的字符级差异段：[(kind, text)]，kind ∈ equal/insert/delete。

    equal+delete 段拼接还原旧文，equal+insert 段拼接还原新文。
    """
    matcher = SequenceMatcher(None, old, new, autojunk=False)
    segments: list[tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            pieces = [("equal", old[i1:i2])]
        elif tag == "delete":
            pieces = [("delete", old[i1:i2])]
        elif tag == "insert":
            pieces = [("insert", new[j1:j2])]
        else:  # replace：先旧文删除，再新文插入
            pieces = [("delete", old[i1:i2]), ("insert", new[j1:j2])]
        for kind, text in pieces:
            if segments and segments[-1][0] == kind:
                segments[-1] = (kind, segments[-1][1] + text)
            else:
                segments.append((kind, text))
    return segments


def diff_texts_rich(old: str, new: str) -> list[DiffHunk]:
    """同 diff_texts，但 replace 块的 new_text 为纯新文，字符级差异放 segments 字段。

    供双栏对比控件使用，避免解析 diff_texts 的 [kind] 标记编码。
    """
    old_paras, new_paras = split_paragraphs(old), split_paragraphs(new)
    matcher = SequenceMatcher(None, old_paras, new_paras, autojunk=False)
    hunks: list[DiffHunk] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            hunks.append(DiffHunk("equal", "\n\n".join(old_paras[i1:i2]), "\n\n".join(new_paras[j1:j2])))
        elif tag == "replace":
            for old_para, new_para in zip(old_paras[i1:i2], new_paras[j1:j2]):
                hunks.append(
                    DiffHunk("replace", old_para, new_para, segments=char_segments(old_para, new_para))
                )
            for extra in old_paras[i1:i2][len(new_paras[j1:j2]):]:
                hunks.append(DiffHunk("delete", extra, ""))
            for extra in new_paras[j1:j2][len(old_paras[i1:i2]):]:
                hunks.append(DiffHunk("insert", "", extra))
        elif tag == "delete":
            hunks.append(DiffHunk("delete", "\n\n".join(old_paras[i1:i2]), ""))
        elif tag == "insert":
            hunks.append(DiffHunk("insert", "", "\n\n".join(new_paras[j1:j2])))
    return hunks


def _char_level_hunks(old_list: list[str], new_list: list[str]) -> list[DiffHunk]:
    hunks: list[DiffHunk] = []
    for old_para, new_para in zip(old_list, new_list):
        segments = char_segments(old_para, new_para)
        joined = " ".join(f"[{kind}]{text}" for kind, text in segments)
        hunks.append(DiffHunk("replace", old_para, joined))
    if len(old_list) != len(new_list):
        for extra in old_list[len(new_list):]:
            hunks.append(DiffHunk("delete", extra, ""))
        for extra in new_list[len(old_list):]:
            hunks.append(DiffHunk("insert", "", extra))
    return hunks
