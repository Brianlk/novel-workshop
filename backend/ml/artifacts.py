"""模型与 metrics.json 的保存/加载路径管理。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_BASE_DIR = Path("ml_artifacts")
DEFAULT_MODEL_NAME = "style_elm"


class ArtifactStore:
    """统一管理 ELM 模型文件与指标文件的存放路径。"""

    def __init__(self, base_dir: str | Path = DEFAULT_BASE_DIR):
        self.base_dir = Path(base_dir)

    def ensure_dirs(self) -> Path:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        return self.base_dir

    def model_path(self, name: str = DEFAULT_MODEL_NAME) -> Path:
        return self.base_dir / f"{name}.npz"

    def metrics_path(self, name: str = DEFAULT_MODEL_NAME) -> Path:
        return self.base_dir / f"{name}.metrics.json"

    def save_model(self, model: Any, metrics: dict[str, Any], name: str = DEFAULT_MODEL_NAME) -> tuple[Path, Path]:
        """保存模型与其指标，返回 (模型路径, 指标路径)。"""
        self.ensure_dirs()
        model_path = model.save(self.model_path(name))
        metrics_path = self.save_metrics(metrics, name)
        return model_path, metrics_path

    def load_model(self, name: str = DEFAULT_MODEL_NAME) -> Any:
        """加载模型；延迟导入以避免与包初始化产生循环依赖。"""
        from backend.ml.elm import ELM

        return ELM.load(self.model_path(name))

    def save_metrics(self, metrics: dict[str, Any], name: str = DEFAULT_MODEL_NAME) -> Path:
        """写入指标 JSON（保留中文，缩进两格）。"""
        self.ensure_dirs()
        path = self.metrics_path(name)
        path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def load_metrics(self, name: str = DEFAULT_MODEL_NAME) -> dict[str, Any]:
        """读取指标 JSON。"""
        return json.loads(self.metrics_path(name).read_text(encoding="utf-8"))
