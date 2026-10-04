"""本地 ONNX 向量后端：CPU 推理 + 自带 WordPiece 分词，无网络依赖。

模型或运行时缺失时工厂返回 None，上层自动降级为纯文风特征检索。
"""
from __future__ import annotations

from pathlib import Path

from backend.embedding.base import EmbeddingSignature

LOCAL_BACKEND_ID = "local-onnx"
LOCAL_MODEL_ID = "bge-small-zh-v1.5"
LOCAL_MODEL_VERSION = "v1"
LOCAL_DIM = 512
MAX_SEQ_LENGTH = 512


class LocalOnnxEmbedding:
    def __init__(self, model_dir: Path):
        import numpy as np
        import onnxruntime as ort

        self._np = np
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        self.vocab = self._load_vocab(model_dir / "vocab.txt")
        self._signature = EmbeddingSignature(
            backend=LOCAL_BACKEND_ID,
            model_id=LOCAL_MODEL_ID,
            model_version=LOCAL_MODEL_VERSION,
            dim=LOCAL_DIM,
        )

    @property
    def signature(self) -> EmbeddingSignature:
        return self._signature

    @staticmethod
    def _load_vocab(path: Path) -> dict[str, int]:
        vocab: dict[str, int] = {}
        with open(path, encoding="utf-8") as handle:
            for index, token in enumerate(handle):
                vocab[token.rstrip("\n")] = index
        return vocab

    def encode(self, texts: list[str]) -> list[list[float]] | None:
        if not texts:
            return None
        np = self._np
        vectors = []
        for text in texts:
            ids = self._tokenize(text)
            input_ids = np.array([ids], dtype=np.int64)
            attention = np.ones_like(input_ids)
            token_type = np.zeros_like(input_ids)
            output = self.session.run(
                None,
                {
                    "input_ids": input_ids,
                    "attention_mask": attention,
                    "token_type_ids": token_type,
                },
            )[0][0]
            mask = attention[0].astype(output.dtype)
            pooled = (output * mask[:, None]).sum(axis=0) / mask.sum()
            norm = (pooled**2).sum() ** 0.5
            vectors.append((pooled / norm).astype(float).tolist() if norm else pooled.astype(float).tolist())
        return vectors

    def _tokenize(self, text: str) -> list[int]:
        tokens = ["[CLS]"]
        for word in self._basic_tokenize(text):
            tokens.extend(self._wordpiece(word))
            if len(tokens) >= MAX_SEQ_LENGTH - 1:
                break
        tokens.append("[SEP]")
        unk = self.vocab.get("[UNK]", 100)
        return [self.vocab.get(token, unk) for token in tokens][:MAX_SEQ_LENGTH]

    @staticmethod
    def _basic_tokenize(text: str) -> list[str]:
        pieces: list[str] = []
        buffer: list[str] = []
        for ch in text:
            if ch.isspace():
                if buffer:
                    pieces.append("".join(buffer))
                    buffer = []
            elif "\u4e00" <= ch <= "\u9fff":
                if buffer:
                    pieces.append("".join(buffer))
                    buffer = []
                pieces.append(ch)
            else:
                buffer.append(ch.lower())
        if buffer:
            pieces.append("".join(buffer))
        return pieces

    def _wordpiece(self, word: str) -> list[str]:
        if len(word) == 1:
            return [word]
        pieces: list[str] = []
        start = 0
        while start < len(word):
            end = len(word)
            piece = None
            while start < end:
                candidate = word[start:end] if start == 0 else f"##{word[start:end]}"
                if candidate in self.vocab:
                    piece = candidate
                    break
                end -= 1
            if piece is None:
                return ["[UNK]"]
            pieces.append(piece)
            start = end
        return pieces


def load_local_backend(models_dir: Path) -> LocalOnnxEmbedding | None:
    """可用则加载本地模型；任何缺失都安静降级为 None。"""
    model_dir = models_dir / LOCAL_MODEL_ID
    if not (model_dir / "model.onnx").is_file() or not (model_dir / "vocab.txt").is_file():
        return None
    try:
        return LocalOnnxEmbedding(model_dir)
    except Exception:
        return None
