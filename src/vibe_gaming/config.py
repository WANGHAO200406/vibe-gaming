"""配置系统 - Pydantic 模型 + YAML 加载 + .env 支持"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


# ---------- 子配置模型 ----------


class APIConfig(BaseModel):
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o"
    max_tokens: int = Field(300, ge=50, le=4096)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    streaming: bool = True

    @field_validator("api_key", mode="before")
    @classmethod
    def resolve_env_var(cls, v: str) -> str:
        if isinstance(v, str) and v.startswith("${") and v.endswith("}"):
            env_name = v[2:-1]
            return os.getenv(env_name, "")
        return v


class FasterWhisperConfig(BaseModel):
    model_size: str = "base"
    device: str = "auto"
    compute_type: str = "int8"
    language: Optional[str] = "zh"


class OpenAIWhisperConfig(BaseModel):
    model: str = "whisper-1"
    language: Optional[str] = "zh"


class STTConfig(BaseModel):
    backend: Literal["faster-whisper", "openai"] = "faster-whisper"
    faster_whisper: FasterWhisperConfig = FasterWhisperConfig()
    openai_whisper: OpenAIWhisperConfig = OpenAIWhisperConfig()


class EdgeTTSConfig(BaseModel):
    voice: str = "zh-CN-YunxiNeural"
    rate: str = "+0%"
    volume: str = "+0%"


class OpenAITTSConfig(BaseModel):
    model: str = "tts-1"
    voice: str = "alloy"
    speed: float = Field(1.0, ge=0.25, le=4.0)


class TTSConfig(BaseModel):
    backend: Literal["edge-tts", "openai"] = "edge-tts"
    edge_tts: EdgeTTSConfig = EdgeTTSConfig()
    openai_tts: OpenAITTSConfig = OpenAITTSConfig()


class VADConfig(BaseModel):
    enabled: bool = True
    energy_threshold: int = 300
    silence_duration: float = 1.5
    min_speech_duration: float = 0.5


class AudioConfig(BaseModel):
    input_device: Optional[int] = None
    output_device: Optional[int] = None
    sample_rate: int = 16000
    channels: int = 1
    vad: VADConfig = VADConfig()


class ScreenCaptureConfig(BaseModel):
    enabled: bool = True
    interval: float = Field(5.0, ge=1.0, le=60.0)
    monitor: int = 0
    backend: Literal["mss", "dxcam"] = "mss"
    max_dimension: int = 1280
    jpeg_quality: int = Field(80, ge=10, le=100)


class PersonaConfig(BaseModel):
    system_prompt: str = "你是一个友好的游戏伙伴。"
    system_prompt_file: Optional[str] = None


class ConversationConfig(BaseModel):
    max_history: int = Field(20, ge=2, le=100)
    max_images_in_context: int = Field(3, ge=0, le=10)


# ---------- 根配置 ----------


class AppConfig(BaseModel):
    api: APIConfig = APIConfig()
    stt: STTConfig = STTConfig()
    tts: TTSConfig = TTSConfig()
    audio: AudioConfig = AudioConfig()
    screen_capture: ScreenCaptureConfig = ScreenCaptureConfig()
    persona: PersonaConfig = PersonaConfig()
    conversation: ConversationConfig = ConversationConfig()


# ---------- 加载函数 ----------


def _resolve_env_vars(text: str) -> str:
    """替换字符串中的 ${ENV_VAR} 为环境变量值"""

    def replacer(match: re.Match) -> str:
        return os.getenv(match.group(1), "")

    return re.sub(r"\$\{(\w+)\}", replacer, text)


def load_config(config_path: str | Path = "config/default.yaml") -> AppConfig:
    """加载 YAML 配置文件，合并 .env 环境变量"""
    load_dotenv()

    config_path = Path(config_path)
    if config_path.exists():
        raw_text = config_path.read_text(encoding="utf-8")
        raw_text = _resolve_env_vars(raw_text)
        raw = yaml.safe_load(raw_text) or {}
    else:
        raw = {}

    config = AppConfig(**raw)

    # 如果指定了外部 system_prompt 文件，读取它
    if config.persona.system_prompt_file:
        prompt_path = Path(config.persona.system_prompt_file)
        if prompt_path.exists():
            content = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
            if isinstance(content, dict) and "system_prompt" in content:
                config.persona.system_prompt = content["system_prompt"]
            elif isinstance(content, str):
                config.persona.system_prompt = content

    return config
