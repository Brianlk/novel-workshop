"""两阶段检索：场景匹配、复用惩罚与多样性。"""
from __future__ import annotations

from backend.services.style_engine.features import StyleAnalyzer
from backend.services.style_engine.retrieval import CandidateChunk, StyleRetriever
from backend.services.style_engine.signature import ContentSignature

analyzer = StyleAnalyzer()
signer = ContentSignature()


def _candidate(chunk_id: int, text: str, scene: str = "narration") -> CandidateChunk:
    signature = signer.build(text)
    return CandidateChunk(
        chunk_id=chunk_id,
        content=text,
        scene=scene,
        metrics=analyzer.analyze(text),
        sketch=signature.sketch,
    )


NARRATION = (
    "暮色顺着山脊漫下来的时候，远处海面上最后一点光也熄灭了，只剩下灯塔每隔十几秒钟转过去的一道白影，"
    "在浓得化不开的雾里显得格外单薄而遥远。"
) * 6

DIALOGUE = ("“你看见信了吗？”他问。\n\n“没有。”她摇头。") * 20

QUERY = (
    "清晨的雾还没有散，山道两旁的草叶上凝着水珠，他背着行囊往上走，"
    "听见远处传来断断续续的钟声，脚步不由得慢了下来。"
) * 6


def test_retrieval_prefers_style_match_over_mismatch():
    candidates = [
        _candidate(1, NARRATION, scene="narration"),
        _candidate(2, DIALOGUE, scene="dialogue"),
    ]
    retriever = StyleRetriever(result_count=1)
    results = retriever.retrieve(QUERY, candidates, query_metrics=analyzer.analyze(QUERY))
    assert [r.chunk_id for r in results] == [1]


def test_content_overlap_is_penalized():
    # 候选 3 与查询文风一致且内容高度重合；候选 1 文风一致但内容独立
    candidates = [
        _candidate(1, NARRATION),
        _candidate(3, QUERY + "他继续向前走。"),
    ]
    retriever = StyleRetriever(result_count=1)
    results = retriever.retrieve(QUERY, candidates, query_metrics=analyzer.analyze(QUERY))
    assert results[0].chunk_id == 1


def test_mmr_avoids_duplicate_candidates():
    duplicated = NARRATION
    candidates = [
        _candidate(1, NARRATION),
        _candidate(2, duplicated),  # 完全相同内容
        _candidate(4, "他站在门口听了一会儿，转身把门带上，屋里只剩下钟摆的声音在走。" * 6),
    ]
    retriever = StyleRetriever(result_count=2)
    results = retriever.retrieve(QUERY, candidates, query_metrics=analyzer.analyze(QUERY))
    ids = [r.chunk_id for r in results]
    # 相同内容的两个候选不应同时入选
    assert not (1 in ids and 2 in ids)


def test_scene_bonus_and_disabled_filter():
    candidates = [
        _candidate(1, NARRATION, scene="narration"),
        _candidate(2, NARRATION, scene="narration"),
        _candidate(5, NARRATION, scene="environment"),
    ]
    candidates[2].is_enabled = False
    retriever = StyleRetriever(result_count=3)
    results = retriever.retrieve(
        QUERY, candidates, query_scene="narration", query_metrics=analyzer.analyze(QUERY)
    )
    assert all(r.chunk_id != 5 for r in results)
    assert len(results) == 2


def test_empty_inputs():
    retriever = StyleRetriever()
    assert retriever.retrieve("", [_candidate(1, NARRATION)]) == []
    assert retriever.retrieve(QUERY, []) == []
