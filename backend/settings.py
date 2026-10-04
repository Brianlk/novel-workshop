"""应用配置：路径解析、默认参数与 Provider 目录。

凭证类信息（API Key）一律不在此处出现，只允许在请求期间驻留内存。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_data_dir() -> Path:
    override = os.environ.get("FLORA_DATA_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".flora-editor"


@dataclass(frozen=True)
class ModelSpec:
    """单个模型的静态能力描述。"""

    id: str
    name: str
    context_window: int
    supports_thinking: bool = False
    thinking_mode: str = "disabled"  # disabled / switchable / always
    description: str = ""


@dataclass(frozen=True)
class ProviderSpec:
    """LLM 服务商的声明式描述。

    thinking_protocol 取值：
    - none：不支持思考参数；
    - reasoning_field：响应中读取 reasoning_content / reasoning 字段；
    - enable_thinking：请求体布尔开关 enable_thinking；
    - effort：请求体 effort 字段控制思考深度。
    """

    id: str
    name: str
    base_url: str
    thinking_protocol: str = "none"
    sampling_params: tuple[str, ...] = ("temperature", "top_p", "max_tokens")
    sampling_note: str = ""
    models: tuple[ModelSpec, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Settings:
    # ---- 路径 ----
    data_dir: Path = field(default_factory=_default_data_dir)
    database_filename: str = "flora_v2.db"

    # ---- 上传与语料规模 ----
    max_upload_bytes: int = 20 * 1024 * 1024
    corpus_max_chunks: int = 5000
    corpus_target_chunk_chars: int = 800
    corpus_min_chunk_chars: int = 200

    # ---- 检索 ----
    retrieval_result_count: int = 5
    retrieval_coarse_multiplier: int = 6
    retrieval_overlap_penalty: float = 0.6
    retrieval_mmr_lambda: float = 0.7

    # ---- Token 预算 ----
    budget_safety_tokens: int = 2048
    budget_warning_ratio: float = 0.85
    estimate_safety_factor: float = 1.15
    default_context_window: int = 65536
    default_max_tokens: int = 8192

    # ---- LLM 请求 ----
    llm_timeout_seconds: int = 180
    llm_max_retries: int = 2

    # ---- 服务监听 ----
    host: str = "127.0.0.1"
    port: int = 0  # 0 = 随机空闲端口

    @property
    def database_path(self) -> Path:
        return self.data_dir / "data" / self.database_filename

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.database_path.as_posix()}"


# ---- 提示词默认文案（v2 全部重拟） ----

GENERATION_SYSTEM_PROMPT = (
    "你是一位中文创作助手。请严格依照给定的设定与限制完成写作；"
    "只输出正文本身，不要说明你的思路。"
)

NATURALIZE_PROMPT = (
    "下面是一篇需要摆脱机器腔的文章。请以人类作者重写自己旧稿的方式通读全文，"
    "清理套话式的连接词、重复的解释、机械的总结句和整齐得反常的排比，"
    "按自然口语的重音调整句子长短。改动可以大胆：合并、拆分、调序都可以，"
    "但故事事实、人物、因果顺序和既有信息必须原样保留。直接输出重写后的全文。"
)

STYLE_REWRITE_PROMPT = (
    "请参考下方片段的语言习惯——句式长短、停顿、标点、修辞密度与段落组织——"
    "对文章做一次整体改写，而不是替换几个词。片段仅用于体会笔触："
    "其中的人物、地名、事件、专有名词与原句一律不得进入正文。"
    "直接输出改写后的全文。"
)

CHAPTER_SUMMARY_PROMPT = (
    "请为下面的章节正文写一段梗概，用于写作进度看板与前后文衔接。要求："
    "用第三人称陈述实际发生的事件，保留关键人物、转折与结果；"
    "不评价文笔，不补充原文没有的信息；控制在 200 字以内。直接输出梗概正文。"
)

RELATION_EXTRACTION_PROMPT = (
    "请从下面的章节正文中抽取角色与角色之间的关系，严格输出 JSON，"
    "不要输出任何解释或代码块标记。JSON 结构为："
    '{"characters": [{"name": "角色名", "aliases": ["别名"], '
    '"role": "protagonist/antagonist/supporting/minor", "profile": "一句话身份描述"}], '
    '"relations": [{"source": "角色名", "target": "角色名", '
    '"kind": "关系类型（如 family/friend/rival/mentor/lover/enemy/associated）", '
    '"description": "一句话关系说明"}]}。'
    "name 必须使用正文中最常用的称呼；relations 中的角色必须出现在 characters 里；"
    "没有把握的关系不要编造。"
)


def _build_providers() -> dict[str, ProviderSpec]:
    catalog = [
        ProviderSpec(
            id="deepseek",
            name="DeepSeek（深度求索）",
            base_url="https://api.deepseek.com",
            thinking_protocol="effort",
            models=(
                ModelSpec("deepseek-v4-flash", "DeepSeek V4 Flash", 1048576, True, "switchable", "快速响应的轻量级模型"),
                ModelSpec("deepseek-v4-pro", "DeepSeek V4 Pro", 1048576, True, "switchable", "高质量深度推理模型"),
            ),
        ),
        ProviderSpec(
            id="openai",
            name="OpenAI",
            base_url="https://api.openai.com/v1",
            sampling_params=("temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty"),
            models=(
                ModelSpec("gpt-4.1", "GPT-4.1", 1047576, False, "disabled", "擅长指令遵循与长文本处理"),
                ModelSpec("gpt-4o", "GPT-4o", 128000, False, "disabled", "OpenAI 旗舰多模态模型"),
                ModelSpec("gpt-4o-mini", "GPT-4o Mini", 128000, False, "disabled", "轻量高效模型"),
            ),
        ),
        ProviderSpec(
            id="moonshot",
            name="Kimi（月之暗面官方）",
            base_url="https://api.moonshot.cn/v1",
            thinking_protocol="reasoning_field",
            models=(
                ModelSpec("kimi-k2.6", "Kimi K2.6", 262144, True, "switchable", "月之暗面长文本旗舰模型"),
                ModelSpec("kimi-k2.5", "Kimi K2.5", 262144, True, "switchable", "兼顾创作质量与复杂推理"),
            ),
        ),
        ProviderSpec(
            id="qwen",
            name="通义千问（阿里云百炼）",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            sampling_params=("temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty"),
            models=(
                ModelSpec("qwen-plus", "Qwen Plus", 131072, False, "disabled", "通用能力、效果与成本均衡"),
                ModelSpec("qwen-turbo", "Qwen Turbo", 131072, False, "disabled", "速度优先的轻量文本模型"),
            ),
        ),
        ProviderSpec(
            id="zhipu",
            name="智谱 GLM",
            base_url="https://open.bigmodel.cn/api/paas/v4",
            thinking_protocol="reasoning_field",
            models=(
                ModelSpec("glm-4.7", "GLM-4.7", 204800, True, "switchable", "智谱高智能长文本模型"),
                ModelSpec("glm-4.7-flashx", "GLM-4.7 FlashX", 204800, True, "switchable", "低延迟版本"),
            ),
        ),
        ProviderSpec(
            id="gemini",
            name="Google Gemini（官方）",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            thinking_protocol="effort",
            sampling_params=("temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty"),
            models=(
                ModelSpec("gemini-2.5-pro", "Gemini 2.5 Pro", 1048576, True, "always", "深度推理模型（内置思考，不可关闭）"),
                ModelSpec("gemini-2.5-flash", "Gemini 2.5 Flash", 1048576, True, "switchable", "快速响应的轻量推理模型"),
            ),
        ),
        ProviderSpec(
            id="xai",
            name="xAI Grok",
            base_url="https://api.x.ai/v1",
            sampling_params=("temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty"),
            models=(ModelSpec("grok-4.3", "Grok 4.3", 262144, False, "disabled", "xAI 官方通用旗舰模型"),),
        ),
        ProviderSpec(
            id="siliconflow",
            name="硅基流动",
            base_url="https://api.siliconflow.com/v1",
            thinking_protocol="enable_thinking",
            models=(
                ModelSpec("moonshotai/Kimi-K2.6", "Kimi K2.6", 262144, True, "switchable", "Kimi 新一代高质量模型"),
                ModelSpec("moonshotai/Kimi-K2-Instruct-0905", "Kimi K2 Instruct 0905", 131072, False, "disabled", "稳定的指令遵循模型"),
            ),
        ),
    ]
    return {spec.id: spec for spec in catalog}


PROVIDERS: dict[str, ProviderSpec] = _build_providers()

TEMPLATE_CATEGORIES: tuple[dict[str, object], ...] = (
    {"id": "character", "name": "人物设定", "order": 1},
    {"id": "background", "name": "背景设定", "order": 2},
    {"id": "plot", "name": "剧情设定", "order": 3},
    {"id": "example", "name": "范例文章", "order": 4},
    {"id": "constraint", "name": "更多约束", "order": 5},
)


def get_settings() -> Settings:
    """构造当前设置；路径类环境变量在调用时读取。"""
    return Settings(data_dir=_default_data_dir())
