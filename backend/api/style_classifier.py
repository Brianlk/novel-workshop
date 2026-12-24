"""文风分类 API：单文本预测与完整风格生成链路。"""
from __future__ import annotations

import json
import re
import uuid
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import SessionDep, TransportDep
from backend.db.entities import CorpusChunk, StyleFeature, StyleSignature
from backend.ml.artifacts import ArtifactStore
from backend.ml.elm import ELM
from backend.ml.features_vec import FEATURE_DIM, FEATURE_ORDER, vectorize
from backend.services.generation.llm.base import ChatClient, ChatMessage, CompletionRequest, LLMError
from backend.services.generation.prompt_builder import PromptBuilder, PromptSegment
from backend.services.style_engine.features import StyleAnalyzer
from backend.services.style_engine.retrieval import CandidateChunk, StyleRetriever
from backend.settings import PROVIDERS

router = APIRouter(prefix="/classify", tags=["style-classifier"])


class PredictRequest(BaseModel):
    text: str
    artifacts_dir: str | None = None
    name: str = "style_elm"


class PipelineRequest(BaseModel):
    text: str
    provider_id: str
    model: str
    api_key: str
    requirement: str | None = None
    corpus_id: int | None = None
    reference_texts: list[str] = Field(default_factory=list)
    artifacts_dir: str | None = None
    name: str = "style_elm"
    max_tokens: int = 0
    temperature: float | None = None
    top_p: float | None = None


_SOURCE_MAX_CHARS = 1500
_CORPUS_FALLBACK_CHARS = 500
_DEFAULT_LENGTH = "600-800 字"
_DEFAULT_REQUIREMENT = (
    f"请按上述范文的文风与叙事节奏，续写或仿写一段 {_DEFAULT_LENGTH} 的中文小说正文，"
    "只输出正文，不要解释。"
)
_LENGTH_PATTERN = re.compile(r"\d+\s*[-~至到]\s*\d+\s*字")

_STYLE_GUIDANCE: dict[str, str] = {
    "罗贯中": (
        "以史传叙事推进，多用短句与四字格；尽量写成一整段或最多 2 段，"
        "每段 400-500 字以上，连续 20 句以上叙事；以句号和分号为主，"
        "少用问号、感叹号和省略号；禁止使用‘我/你/他/她/们/自己/这/那’等现代代词，"
        "一律用人物姓名、字号或文言称谓（如玄德、孟德、本初、其、之、此、彼、吾、汝）；"
        "多用‘不、未、无、莫、非、勿’等文言否定；保留必要人物对话但不通篇对白。"
    ),
    "施耐庵": (
        "采用《水浒传》式白话动作叙事，以打斗与言行推进情节，节奏短促豪放；"
        "段落偏短、每段约 250-320 字、每段 7-8 句，可穿插单句短段，"
        "不要写成 450 字以上的绵密长段；以短句为主，长句占比不超过三成半，"
        "避免‘一边…一边…心想…’式逗号串联的长定语与心理铺陈；"
        "逗号密集（约 76/千字）、句号约 25/千字，适当使用分号（约 3/千字），"
        "少用冒号、问号、感叹号；现代代词控制在约 14/千字，"
        "人物多用姓名或绰号（如武松、鲁智深、那汉子）而非‘他/自己/这/那’指代；"
        "少用‘会/能/该/须’等能愿动词、‘很/十分/极’等程度副词与‘因为/所以’因果铺陈；"
        "引号与对白占比约三成，保留必要对话但不通篇你来我往。"
    ),
    "吴承恩": (
        "采用《西游记》章回体神魔志怪笔法，韵散结合，穿插诗词、偈语与对仗铺陈，"
        "章末可缀‘且听下回分解’；行文尽量不用逗号，以句号、冒号、引号断句，"
        "平均句长约 18-20 字、多用短句；段落长度约 200-250 字、每段约 10-12 句，"
        "不要频繁单句分段；引号与对白占比约五成，保留人物对白，"
        "多用‘行者、八戒、师父、我、你、他’等人物称谓与代词，"
        "多用‘不、未、无、莫’等否定词与‘啊、呀、罢’语气词，"
        "可适度使用感叹号与冒号，少用分号，保持灵动诙谐节奏。"
    ),
    "曹雪芹": (
        "细腻描摹日常起居与人物情态，长句铺陈、用词雅致；"
        "段落较长、每段约七八句，少用分号，人物对白生活化且占比高、贴合身份，"
        "保持《红楼梦》式的含蓄绵密节奏。"
    ),
}


def _style_guidance(author: str) -> str:
    """按识别出的作者返回具体风格约束，未知作者给出通用约束。"""
    return _STYLE_GUIDANCE.get(
        author,
        "严格贴合识别出的作者文风：句式、用词、对白占比与叙事节奏均与参考范文一致，"
        "避免现代口语与出戏表达。",
    )


def _effective_requirement(requirement: str | None) -> str:
    """用户未指定篇幅时默认 600-800 字，匹配训练切片长度以减少短文本统计偏差。"""
    text = (requirement or "").strip()
    if not text:
        return _DEFAULT_REQUIREMENT
    if _LENGTH_PATTERN.search(text):
        return text
    return f"{text}；篇幅 {_DEFAULT_LENGTH}，只输出正文，不要解释。"


def _cosine_similarity(a: Any, b: Any) -> float:
    """计算两段 27 维特征向量的余弦相似度。"""
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _evaluate_consistency(
    original_author: str,
    generated_distribution: Mapping[str, float],
    original_vector: Any,
    generated_vector: Any,
    generated_author: str | None = None,
) -> tuple[bool, str, float, float, int]:
    """评估生成文与原作者风格是否一致：仅当 ELM top1 为目标作者才通过。

    返回 (是否一致, 判定依据, 目标作者概率, 特征余弦相似度, 目标作者排名)。
    top1 是别人时无论 target_prob 多高、排名是否前 2、余弦多接近，一律判不一致，
    reason 明确写出 top1 作者与目标作者及其概率。
    """
    scores = sorted(generated_distribution.items(), key=lambda item: -item[1])
    top1_author, max_prob = scores[0] if scores else ("", 0.0)
    target_prob = float(generated_distribution.get(original_author, 0.0))
    rank = next(
        (i + 1 for i, (name, _) in enumerate(scores) if name == original_author),
        len(scores) + 1,
    )
    vector_cos = _cosine_similarity(original_vector, generated_vector)

    is_target_top1 = top1_author == original_author and (
        generated_author is None or generated_author == original_author
    )
    if is_target_top1:
        return (
            True,
            f"ELM top1 为目标作者 {original_author}({max_prob * 100:.1f}%)",
            target_prob,
            vector_cos,
            rank,
        )
    shown_top1 = generated_author or top1_author
    shown_top1_prob = float(generated_distribution.get(shown_top1, max_prob))
    return (
        False,
        f"ELM top1 为 {shown_top1}({shown_top1_prob * 100:.1f}%)，"
        f"非目标作者 {original_author}({target_prob * 100:.1f}%)",
        target_prob,
        vector_cos,
        rank,
    )


@lru_cache(maxsize=8)
def _author_feature_means(corpus_dir: str) -> dict[str, np.ndarray]:
    """按训练切片参数计算语料中各作者的 27 维特征均值，供定量反馈引用目标值。"""
    from backend.ml.dataset import slice_author_corpus, vectorize_samples

    base = Path(corpus_dir)
    if not base.is_dir():
        return {}
    texts: dict[str, str] = {}
    for path in sorted(base.glob("*.txt")):
        try:
            texts[path.stem] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
    if not texts:
        return {}
    samples = slice_author_corpus(texts, target_chars=800, min_chars=200)
    if not samples:
        return {}
    X, y, encoder = vectorize_samples(samples)
    return {name: X[y == i].mean(axis=0) for i, name in enumerate(encoder.classes_)}


_RETRY_ACTION: dict[str, str] = {
    "罗贯中": (
        "请写成一整段或最多 2 段、每段 400-500 字、连续 20 句以上，"
        "禁用现代代词，多用句号和分号"
    ),
    "吴承恩": (
        "请改用《西游记》章回体：尽量不用逗号，以句号、冒号、引号断句，"
        "平均句长 18-20 字、段落 200-250 字且每段 10-12 句，"
        "加入诗词偈语与对仗、保留人物对白与代词，多用感叹号与冒号、少用分号"
    ),
    "施耐庵": (
        "请改用《水浒传》式短促动作叙事：段落约 250-320 字、每段 7-8 句，"
        "以短句为主、长句占比不超过三成半，避免逗号串联的长定语与心理铺陈；"
        "逗号密集、句号约 25/千字、适当用分号，现代代词控制在约 14/千字，"
        "人物多用姓名绰号而非‘他/自己/这/那’，少用能愿动词与程度副词，"
        "对白与引号占比约三成"
    ),
    "曹雪芹": "请用长句铺陈、段落较长、对白生活化且占比高、少用分号",
}


def _quantitative_feedback(
    *,
    original_author: str,
    generated_author: str,
    target_prob: float,
    vector_cos: float,
    generated_vector: Any,
    author_means: Mapping[str, np.ndarray],
    fallback_target: Any,
) -> str:
    """按 Top 偏差维度给出带具体数值的修正反馈。"""
    gen = np.asarray(generated_vector, dtype=float)
    target = author_means.get(original_author)
    target = np.asarray(target, dtype=float) if target is not None else np.asarray(fallback_target, dtype=float)
    diff = np.abs(gen - target)
    top = [int(i) for i in np.argsort(diff)[::-1][:4] if i < len(FEATURE_ORDER)]
    gaps = "、".join(
        f"{FEATURE_ORDER[i]}={gen[i]:.2f}（目标≈{target[i]:.2f}）" for i in top
    )
    action = _RETRY_ACTION.get(
        original_author, "请严格贴合目标作者范文的句式、标点、段落与对白习惯"
    )
    return (
        f"上一版被识别为 {generated_author}（目标 {original_author} "
        f"目标概率 {target_prob * 100:.1f}%，余弦 {vector_cos:.2f}）。"
        f"主要偏差：{gaps}。"
        f"{action}，重写 {_DEFAULT_LENGTH}。"
    )


def _default_corpus_dir() -> Path:
    """项目根目录下的 data/corpus，可被测试替换。"""
    return Path(__file__).resolve().parents[2] / "data" / "corpus"


def _corpus_fallback(author: str | None, chars: int = _CORPUS_FALLBACK_CHARS) -> str:
    """按作者名从 data/corpus/<作者>.txt 取约 500 字作为参考片段兜底。"""
    if not author:
        return ""
    path = _default_corpus_dir() / f"{author}.txt"
    if not path.is_file():
        return ""
    try:
        content = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""
    if len(content) <= chars:
        return content
    start = (len(content) - chars) // 2
    return content[start : start + chars].strip()


def _save_radar(original: Any, generated: Any) -> str:
    """把雷达图保存到 app_factory 挂载的 reports 目录，返回浏览器可访问的 URL。"""
    from backend.viz.charts import plot_style_radar

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    filename = f"style_radar_{uuid.uuid4().hex}.png"
    plot_style_radar(original, generated, reports_dir / filename)
    return f"/reports/{filename}"


def _build_prompt_text(
    *,
    source_excerpt: str,
    author: str,
    references: list[str],
    requirement: str,
    feedback: str | None = None,
) -> str:
    """组装包含作者风格约束、原文、参考片段与写作要求的提示词。"""
    segments = [
        PromptSegment(
            kind="system_prefix",
            content=(
                f"你是中文写作助手，识别到的作者风格为 {author}。\n"
                f"【风格约束】{_style_guidance(author)}\n"
                f"【输入原文】\n{source_excerpt}"
            ),
        ),
    ]
    if references:
        segments.append(
            PromptSegment(
                kind="example",
                content="\n\n".join(references),
                title="【参考片段】",
                droppable=True,
            )
        )
    constraint = f"{feedback}\n{requirement}" if feedback else requirement
    segments.append(
        PromptSegment(
            kind="constraint",
            content=constraint,
            title="【写作要求】",
        ),
    )
    return PromptBuilder(segments).build().text


@lru_cache(maxsize=8)
def _load_model(artifacts_dir: str, name: str) -> ELM:
    """同一路径的模型只加载一次，避免重复 ELM.load。"""
    return ArtifactStore(artifacts_dir).load_model(name)


def _get_model(artifacts_dir: str | None, name: str) -> ELM:
    directory = str(artifacts_dir or ArtifactStore().base_dir)
    try:
        return _load_model(directory, name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="文风分类模型未训练，请先运行训练脚本") from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=f"文风分类模型不可用：{exc}") from exc


@lru_cache(maxsize=8)
def _load_class_names(artifacts_dir: str, name: str) -> list[str] | None:
    """读取 <artifacts_dir>/<name>.metrics.json 的 classes 列表，缓存避免重复读盘。

    文件缺失、JSON 损坏或 classes 缺失/为空时返回 None，调用方回退为字符串索引。
    """
    metrics_path = Path(artifacts_dir) / f"{name}.metrics.json"
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    classes = data.get("classes")
    if not isinstance(classes, list) or not classes:
        return None
    return [str(item) for item in classes]


def _get_class_names(artifacts_dir: str | None, name: str) -> list[str] | None:
    directory = str(artifacts_dir or ArtifactStore().base_dir)
    return _load_class_names(directory, name)


def _predict_style(
    model: ELM, text: str, class_names: Sequence[str] | None = None
) -> tuple[str, int, dict[str, float]]:
    """返回 (作者名, 整数索引, 作者名->概率)。class_names 不可用时回退字符串索引。"""
    vector = vectorize(text).reshape(1, FEATURE_DIM)
    label = int(model.predict(vector)[0])
    probabilities = model.predict_proba(vector)[0]
    classes = list(model.classes_) if model.classes_ is not None else [label]
    if class_names and len(class_names) >= len(classes):
        names = [str(class_names[index]) for index in range(len(classes))]
    else:
        names = [str(item) for item in classes]
    predicted_author = names[classes.index(label)] if label in classes else str(label)
    distribution = {
        name: round(float(score), 6) for name, score in zip(names, probabilities)
    }
    return predicted_author, label, distribution


def _retrieve_similar(
    session: Session,
    text: str,
    corpus_id: int | None,
    reference_texts: list[str],
    author: str | None = None,
    limit: int = 3,
) -> list[str]:
    results = list(reference_texts)
    if corpus_id is not None:
        chunks = session.scalars(select(CorpusChunk).where(CorpusChunk.corpus_id == corpus_id)).all()
        candidates: list[CandidateChunk] = []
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
        if candidates:
            retriever = StyleRetriever(result_count=limit)
            results.extend(
                item.content
                for item in retriever.retrieve(text, candidates, query_metrics=StyleAnalyzer().analyze(text))
            )
    if not results and author:
        fallback = _corpus_fallback(author)
        if fallback:
            results.append(fallback)
    return results[:limit]


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "feature_dim": FEATURE_DIM, "feature_order": list(FEATURE_ORDER)}


@router.post("/predict")
def predict(request: PredictRequest) -> dict:
    text = (request.text or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="文本不能为空")
    model = _get_model(request.artifacts_dir, request.name)
    class_names = _get_class_names(request.artifacts_dir, request.name)
    author, index, distribution = _predict_style(model, text, class_names)
    return {
        "predicted_author": author,
        "predicted_index": index,
        "probabilities": distribution,
        "class_names": class_names,
        "feature_dim": FEATURE_DIM,
        "author": author,
    }


@router.post("/style-pipeline")
def style_pipeline(
    request: PipelineRequest,
    session: Session = SessionDep,
    transport: Any = TransportDep,
) -> dict:
    text = (request.text or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="文本不能为空")
    if request.provider_id not in PROVIDERS:
        raise HTTPException(status_code=422, detail=f"未注册的 provider_id：{request.provider_id}")
    if not request.api_key or not request.api_key.strip():
        raise HTTPException(status_code=422, detail="API Key 不能为空")

    model = _get_model(request.artifacts_dir, request.name)
    class_names = _get_class_names(request.artifacts_dir, request.name)
    author, index, distribution = _predict_style(model, text, class_names)
    references = _retrieve_similar(
        session, text, request.corpus_id, request.reference_texts, author=author
    )

    source_excerpt = text[:_SOURCE_MAX_CHARS]
    requirement = _effective_requirement(request.requirement)
    prompt_text = _build_prompt_text(
        source_excerpt=source_excerpt,
        author=author,
        references=references,
        requirement=requirement,
    )
    client = ChatClient(request.provider_id, request.api_key, transport=transport)

    def _complete(prompt: str) -> str:
        completion = CompletionRequest(
            messages=[ChatMessage(role="user", content=prompt)],
            model=request.model,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )
        try:
            response = client.complete(completion)
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=f"LLM 调用失败：{exc}") from exc
        if not response.text or not response.text.strip():
            raise HTTPException(status_code=502, detail="LLM 返回正文为空，请检查模型或服务商响应")
        return response.text

    original_vector = vectorize(text)
    author_means = _author_feature_means(str(_default_corpus_dir()))

    def _assess(generated: str) -> tuple[str, int, dict[str, float], bool, str, float, float]:
        gen_author, gen_index, gen_dist = _predict_style(model, generated, class_names)
        consistent, reason, target_prob, vector_cos, _ = _evaluate_consistency(
            author, gen_dist, original_vector, vectorize(generated), gen_author
        )
        return gen_author, gen_index, gen_dist, consistent, reason, target_prob, vector_cos

    generated_text = _complete(prompt_text)
    generated_author, generated_index, generated_distribution, style_consistent, consistency_reason, target_author_prob, vector_cosine = _assess(generated_text)
    attempts = 1
    retry_used = False
    retry_feedback: str | None = None
    if not style_consistent:
        retry_used = True
        attempts = 2
        retry_feedback = _quantitative_feedback(
            original_author=author,
            generated_author=generated_author,
            target_prob=target_author_prob,
            vector_cos=vector_cosine,
            generated_vector=vectorize(generated_text),
            author_means=author_means,
            fallback_target=original_vector,
        )
        retry_prompt = _build_prompt_text(
            source_excerpt=source_excerpt,
            author=author,
            references=references,
            requirement=requirement,
            feedback=retry_feedback,
        )
        try:
            candidate_text = _complete(retry_prompt)
        except HTTPException:  # 修正重生成失败时保留第一版，避免整条链路失败
            candidate_text = ""
        if candidate_text.strip():
            prompt_text = retry_prompt
            generated_text = candidate_text
            generated_author, generated_index, generated_distribution, style_consistent, consistency_reason, target_author_prob, vector_cosine = _assess(generated_text)

    radar_image: str | None = None
    radar_error: str | None = None
    try:
        radar_image = _save_radar(original_vector, vectorize(generated_text))
    except Exception as exc:  # 图表能力缺失不应使整条链路失败
        radar_error = str(exc)

    return {
        "original_author": author,
        "original_probabilities": distribution,
        "author": author,
        "probabilities": distribution,
        "predicted_index": index,
        "class_names": class_names,
        "references": references,
        "prompt": prompt_text,
        "generated_text": generated_text,
        "generated_author": generated_author,
        "generated_probabilities": generated_distribution,
        "generated_index": generated_index,
        "style_consistent": style_consistent,
        "consistency_reason": consistency_reason,
        "target_author_prob": round(target_author_prob, 6),
        "vector_cosine": round(vector_cosine, 6),
        "retry_used": retry_used,
        "attempts": attempts,
        "retry_feedback": retry_feedback,
        "radar_image": radar_image,
        "radar_error": radar_error,
    }
