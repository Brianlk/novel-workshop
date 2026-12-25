"""补充实验脚本：WorkBuddy 评审严谨性缺口复验。

覆盖：hidden=512 参数网格复验与 hidden=1024、最优参数多种子稳定性、扩增算法口径说明、
四位作者闭环原文识别完整概率表、模型体积与延迟口径。

复用 backend.ml.sweep_params.run_trial、train_elm.load_author_corpus、
dataset.slice_author_corpus/stratified_split 与 backend.api.style_classifier 的现有
pipeline 逻辑，不重复实现训练/推理，不保存或覆盖主模型，不触碰真实数据库与 API Key。
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from backend.api import style_classifier as sc
from backend.api.style_classifier import PipelineRequest, style_pipeline
from backend.ml import sweep_params
from backend.ml.dataset import slice_author_corpus, stratified_split
from backend.ml.train_elm import augment_training_samples, load_author_corpus

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "data" / "corpus"
DEFAULT_ARTIFACTS = ROOT / "ml_artifacts"
DEFAULT_TEST_SAMPLES = ROOT / "test_samples"
DEFAULT_OUT = DEFAULT_ARTIFACTS / "supplement"

BASE: dict[str, Any] = {
    "hidden": 512,
    "augment_times": 1,
    "train_ratio": 0.8,
    "seed": 42,
    "target_chars": 800,
    "min_chars": 200,
}


def _trial_config(**overrides: Any) -> dict[str, Any]:
    config = dict(BASE)
    config.update(overrides)
    return config


def run_parameter_recheck(samples: Any) -> list[dict[str, Any]]:
    """复验 hidden=512 下的扩增倍数/训练比例网格，并加跑 hidden=1024。"""
    specs: list[tuple[str, Any, dict[str, Any]]] = [
        ("augment_times", value, _trial_config(hidden=512, augment_times=value, train_ratio=0.8, seed=42))
        for value in (0, 1, 2)
    ]
    specs += [
        ("train_ratio", value, _trial_config(hidden=512, augment_times=1, train_ratio=value, seed=42))
        for value in (0.6, 0.7, 0.8)
    ]
    specs.append(("hidden", 1024, _trial_config(hidden=1024, augment_times=1, train_ratio=0.8, seed=42)))

    rows: list[dict[str, Any]] = []
    for param, value, config in specs:
        metrics = sweep_params.run_trial(samples, config)
        rows.append(
            {
                "param": param,
                "param_value": value,
                "hidden": config["hidden"],
                "augment_times": config["augment_times"],
                "train_ratio": config["train_ratio"],
                "seed": config["seed"],
                **metrics,
            }
        )
    return rows


def run_multiseed(samples: Any, seeds: tuple[int, ...] = (42, 1, 2, 3, 4)) -> dict[str, Any]:
    """最优参数（hidden=512, augment=1, ratio=0.8）下多种子复验，输出均值±标准差。"""
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        metrics = sweep_params.run_trial(samples, _trial_config(seed=seed))
        runs.append(
            {
                "seed": seed,
                "test_accuracy": metrics["test_accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
        )
    acc = [item["test_accuracy"] for item in runs]
    f1 = [item["macro_f1"] for item in runs]
    return {
        "params": {k: BASE[k] for k in ("hidden", "augment_times", "train_ratio")},
        "runs": runs,
        "test_accuracy_mean": round(statistics.mean(acc), 6),
        "test_accuracy_std": round(statistics.stdev(acc), 6),
        "macro_f1_mean": round(statistics.mean(f1), 6),
        "macro_f1_std": round(statistics.stdev(f1), 6),
    }


def augmentation_explanation(corpus_dir: Path) -> dict[str, Any]:
    """说明「扩增倍数=1」的具体操作、作用范围与测试集条数。"""
    authors = load_author_corpus(corpus_dir)
    samples = slice_author_corpus(authors, target_chars=BASE["target_chars"], min_chars=BASE["min_chars"])
    train_raw, test_raw = stratified_split(samples, train_ratio=BASE["train_ratio"], seed=BASE["seed"])
    train_aug = augment_training_samples(train_raw, BASE["augment_times"], BASE["seed"])
    return {
        "augment_times": BASE["augment_times"],
        "n_samples": len(samples),
        "n_train_raw": len(train_raw),
        "n_train_augmented": len(train_aug),
        "n_test": len(test_raw),
        "operations": [
            "augment_text(text, rng, synonym_rate=0.1, shuffle=True)",
            "synonym_replace：以 rate=0.1 概率把 _SYNONYMS 中 10 组词替换为同义词（如高兴→喜悦、忽然→骤然）",
            "shuffle_sentences：按中文句末标点 [。！？!?；;]+ 切分后随机重排句子并保留各句标点",
            "paraphrase_roundtrip = shuffle_sentences(synonym_replace(...))，离线不访问外部翻译接口",
            "perturb_features（特征层高斯扰动）在 augment_training_samples 中未被调用",
        ],
        "callsite": (
            "backend/ml/train_elm.py:126 train_samples = augment_training_samples(train_samples, "
            "args.augment_times, args.seed)；位于 stratified_split 之后，仅作用于 train_samples，"
            "test_samples 未经过扩增。"
        ),
        "conclusion": (
            f"扩增倍数=1 表示对每条原始训练样本额外生成 1 条增强文本（训练集由 {len(train_raw)} 条变为 "
            f"{len(train_aug)} 条，即 2 倍），只作用于训练集；测试集保持原始 {len(test_raw)} 条不变，"
            "故不存在测试集泄漏。"
        ),
    }


def run_closed_loop_probabilities(test_samples_dir: Path) -> list[dict[str, Any]]:
    """用 test_samples 四个 txt 跑现有 pipeline（fake transport 返回原文以跳过真实 LLM），记录原文识别概率。"""
    rows: list[dict[str, Any]] = []
    original_save_radar = sc._save_radar
    sc._save_radar = lambda original, generated: None  # 避免补充脚本写 reports/ 目录
    try:
        for path in sorted(test_samples_dir.glob("*.txt")):
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            transport = SimpleNamespace(
                post_json=lambda url, headers, payload, timeout, content=text: {
                    "choices": [{"message": {"content": content}}]
                }
            )
            request = PipelineRequest(
                text=text,
                provider_id="deepseek",
                model="deepseek-v4-flash",
                api_key="supplement-no-network",
            )
            body = style_pipeline(request, session=None, transport=transport)
            rows.append(
                {
                    "file": path.name,
                    "target_author": path.stem,
                    "top1": body["original_author"],
                    "original_probabilities": body["original_probabilities"],
                    "target_prob": body["target_author_prob"],
                    "vector_cosine": body["vector_cosine"],
                    "style_consistent": body["style_consistent"],
                    "generated_author": body["generated_author"],
                    "attempts": body["attempts"],
                }
            )
    finally:
        sc._save_radar = original_save_radar
    return rows


def model_size_and_latency(artifacts_dir: Path, sample_text: str) -> dict[str, Any]:
    """读取 style_elm.npz 的参数量与 dtype，并实测 edge/pi_run.py 单次推理耗时。"""
    from edge.pi_run import predict_author

    model_path = artifacts_dir / "style_elm.npz"
    arrays: dict[str, dict[str, Any]] = {}
    with np.load(model_path, allow_pickle=False) as data:
        for key in data.files:
            arr = data[key]
            arrays[key] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "count": int(arr.size),
                "nbytes": int(arr.nbytes),
            }
        trainable = sum(int(data[k].size) for k in ("W", "b", "beta"))
    latencies = [predict_author(model_path, sample_text)["elapsed_ms"] for _ in range(3)]
    return {
        "file": str(model_path),
        "file_bytes": model_path.stat().st_size,
        "trainable_params": trainable,
        "arrays": arrays,
        "edge_latency_ms_runs": latencies,
        "edge_latency_ms_mean": round(statistics.mean(latencies), 3),
        "latency_scope": (
            "0.9 ms 口径来自 edge/pi_run.py 的 infer()：计时起点在 vectorize(text) 之前、终点在 "
            "model.predict + predict_proba 之后，即 CPU 上含 27 维特征提取 + ELM 前向推理的单次耗时，"
            "不含模型加载（load_model 在计时之外）、不含数据库与 LLM 调用。"
        ),
    }


def build_markdown(result: dict[str, Any]) -> str:
    """把结构化结果渲染为 supplement_results.md。"""
    lines = [
        "# ELM 文风分类器补充实验报告",
        "",
        "复用现有 `sweep_params.run_trial`、`train_elm.load_author_corpus`、`dataset` 与 "
        "`style_classifier.style_pipeline` 逻辑，不修改训练/推理代码，不覆盖主模型，不触碰真实数据库与 API Key。",
        "",
        "## 1. hidden=512 参数复验与 hidden=1024",
        "",
        "| 参数 | 取值 | hidden | augment_times | train_ratio | seed | 训练集准确率 | 测试集准确率 | 宏平均 F1 | 加权 F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["parameter_recheck"]:
        lines.append(
            f"| {row['param']} | {row['param_value']} | {row['hidden']} | {row['augment_times']} | "
            f"{row['train_ratio']} | {row['seed']} | {row['train_accuracy']:.6f} | "
            f"{row['test_accuracy']:.6f} | {row['macro_f1']:.6f} | {row['weighted_f1']:.6f} |"
        )

    ms = result["multiseed"]
    lines += [
        "",
        "## 2. 最优参数多种子复验（hidden=512, augment_times=1, train_ratio=0.8）",
        "",
        "| seed | 测试集准确率 | 宏平均 F1 |",
        "|---:|---:|---:|",
    ]
    for row in ms["runs"]:
        lines.append(f"| {row['seed']} | {row['test_accuracy']:.6f} | {row['macro_f1']:.6f} |")
    lines += [
        "",
        f"- 测试集准确率：{ms['test_accuracy_mean']:.6f} ± {ms['test_accuracy_std']:.6f}（均值 ± 样本标准差）",
        f"- 宏平均 F1：{ms['macro_f1_mean']:.6f} ± {ms['macro_f1_std']:.6f}（均值 ± 样本标准差）",
        "",
        "## 3. 扩增算法说明",
        "",
    ]
    aug = result["augmentation"]
    lines.append(f"- 原始样本 {aug['n_samples']} 条；8:2 分层划分后原始训练集 {aug['n_train_raw']} 条、测试集 {aug['n_test']} 条。")
    lines.append(f"- 扩增倍数=1 后训练集 {aug['n_train_augmented']} 条（2 倍），测试集仍为 {aug['n_test']} 条。")
    lines += [f"- {op}" for op in aug["operations"]]
    lines += [f"- 调用处：{aug['callsite']}", f"- 结论：{aug['conclusion']}", ""]

    lines += [
        "## 4. 四位作者闭环原文识别完整概率表",
        "",
        "以 `test_samples/` 四个 txt 为输入，走现有 `/api/classify/style-pipeline` 逻辑，"
        "用 fake transport 返回输入原文跳过真实 LLM（生成文=原文，故 `vector_cosine=1.000`，"
        "`target_prob` 为原文对目标作者的概率）。",
        "",
        "| 目标作者 | 原文 top1 | 吴承恩 | 施耐庵 | 曹雪芹 | 罗贯中 | target_prob | vector_cosine | 一致性 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    order = ["吴承恩", "施耐庵", "曹雪芹", "罗贯中"]
    for row in result["closed_loop"]:
        probs = row["original_probabilities"]
        cells = " | ".join(f"{probs.get(name, 0.0):.4f}" for name in order)
        lines.append(
            f"| {row['target_author']} | {row['top1']} | {cells} | "
            f"{row['target_prob']:.4f} | {row['vector_cosine']:.4f} | "
            f"{'通过' if row['style_consistent'] else '未通过'} |"
        )

    info = result["model_size"]
    lines += [
        "",
        "## 5. 模型体积与延迟口径",
        "",
        f"- 模型文件：`{info['file']}`，文件字节数 **{info['file_bytes']}** B，"
        f"可训练参数量（W + b + beta）**{info['trainable_params']}**。",
        "",
        "| 数组 | shape | dtype | 元素数 | 字节数 |",
        "|---|---|---|---:|---:|",
    ]
    for key, meta in info["arrays"].items():
        lines.append(
            f"| `{key}` | {meta['shape']} | {meta['dtype']} | {meta['count']} | {meta['nbytes']} |"
        )
    lines += [
        "",
        f"- edge/pi_run.py 实测单次耗时：{', '.join(f'{v:.3f}' for v in info['edge_latency_ms_runs'])} ms，"
        f"均值 {info['edge_latency_ms_mean']:.3f} ms。",
        f"- 口径说明：{info['latency_scope']}",
        "",
    ]
    return "\n".join(lines)


def build_summary(result: dict[str, Any]) -> str:
    """简洁摘要文本。"""
    ms = result["multiseed"]
    aug = result["augmentation"]
    info = result["model_size"]
    lines = [
        "ELM 补充实验摘要",
        "=================",
        "1. 参数复验（hidden=512 网格 + hidden=1024）：",
    ]
    for row in result["parameter_recheck"]:
        lines.append(
            f"   {row['param']}={row['param_value']}: train_acc={row['train_accuracy']:.6f} "
            f"test_acc={row['test_accuracy']:.6f} macro_f1={row['macro_f1']:.6f} "
            f"weighted_f1={row['weighted_f1']:.6f}"
        )
    lines += [
        "2. 多种子（42,1,2,3,4）：",
        f"   test_acc = {ms['test_accuracy_mean']:.6f} ± {ms['test_accuracy_std']:.6f}",
        f"   macro_f1 = {ms['macro_f1_mean']:.6f} ± {ms['macro_f1_std']:.6f}",
        "3. 扩增：倍数=1 仅作用于训练集，"
        f"{aug['n_train_raw']}→{aug['n_train_augmented']} 条，测试集保持原始 {aug['n_test']} 条。",
        "4. 四位作者闭环原文识别：",
    ]
    for row in result["closed_loop"]:
        lines.append(
            f"   {row['target_author']}: top1={row['top1']} "
            f"target_prob={row['target_prob']:.4f} cosine={row['vector_cosine']:.4f} "
            f"一致={row['style_consistent']}"
        )
    lines += [
        f"5. 模型：{info['file_bytes']} B，可训练参数 {info['trainable_params']}，"
        f"edge 实测 {info['edge_latency_ms_mean']:.3f} ms（含 27 维特征提取 + ELM 前向推理，不含加载）。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Any = None) -> None:
    """执行全部补充实验并写出三份结果文件。"""
    parser = argparse.ArgumentParser(description="ELM 文风分类器补充实验")
    parser.add_argument("--corpus-dir", default=str(DEFAULT_CORPUS))
    parser.add_argument("--test-samples-dir", default=str(DEFAULT_TEST_SAMPLES))
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    corpus_dir = Path(args.corpus_dir)
    artifacts_dir = Path(args.artifacts_dir)
    test_samples_dir = Path(args.test_samples_dir)
    out_dir = Path(args.out_dir)

    authors = load_author_corpus(corpus_dir)
    samples = slice_author_corpus(
        authors, target_chars=BASE["target_chars"], min_chars=BASE["min_chars"]
    )
    if len(samples) < 2:
        raise ValueError("有效样本不足 2 条，请检查语料目录")

    sample_text = (test_samples_dir / "吴承恩.txt").read_text(encoding="utf-8").strip()
    result: dict[str, Any] = {
        "parameter_recheck": run_parameter_recheck(samples),
        "multiseed": run_multiseed(samples),
        "augmentation": augmentation_explanation(corpus_dir),
        "closed_loop": run_closed_loop_probabilities(test_samples_dir),
        "model_size": model_size_and_latency(artifacts_dir, sample_text),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "supplement_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "supplement_results.md").write_text(build_markdown(result), encoding="utf-8")
    (out_dir / "supplement_summary.txt").write_text(build_summary(result), encoding="utf-8")
    print(build_summary(result))
    print(f"结果已写入 {out_dir}")


if __name__ == "__main__":  # pragma: no cover
    main()
