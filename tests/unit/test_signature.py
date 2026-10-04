"""内容签名：Simhash 与 sketch 重合度。"""
from __future__ import annotations

from backend.services.style_engine.signature import ContentSignature

TEXT_A = "灯塔在雾里转了一圈又一圈，守塔的人始终没有说话，海面安静得像一块铁。"
TEXT_A_COPY = "灯塔在雾里转了一圈又一圈，守塔的人始终没有说话，海面安静得像一块铁。"
TEXT_B = "股票开盘后一路走低，分析师提醒投资者注意仓位，市场情绪偏于谨慎观望。"


def test_identical_text_full_overlap():
    signer = ContentSignature()
    a = signer.build(TEXT_A)
    b = signer.build(TEXT_A_COPY)
    assert ContentSignature.overlap(a, b) == 1.0
    assert ContentSignature.fingerprint_similarity(a, b) == 1.0


def test_disjoint_text_low_overlap():
    signer = ContentSignature()
    a = signer.build(TEXT_A)
    b = signer.build(TEXT_B)
    assert ContentSignature.overlap(a, b) < 0.2


def test_partial_overlap_between_extremes():
    signer = ContentSignature()
    shared = "夜里起了南风，雾被吹散了一些，" * 10
    a = signer.build(shared + "灯塔的光第一次照到了海湾对岸的礁石上。" * 10)
    b = signer.build(shared + "码头的灯下有人收拾渔网，说着白天的见闻。" * 10)
    full = signer.build(shared * 2)
    none_overlap = ContentSignature.overlap(signer.build(TEXT_A), signer.build(TEXT_B))

    partial = ContentSignature.overlap(a, b)
    total = ContentSignature.overlap(a, full)
    assert none_overlap < partial < total


def test_empty_text_signature():
    signer = ContentSignature()
    empty = signer.build("")
    assert empty.sketch == ()
    assert ContentSignature.overlap(empty, signer.build(TEXT_A)) == 0.0
