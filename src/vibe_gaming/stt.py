"""语音转文字模块 - faster-whisper 本地 + OpenAI Whisper API 云端"""

from __future__ import annotations

import asyncio
import io
import logging
from abc import ABC, abstractmethod

import numpy as np

from .config import APIConfig, STTConfig

logger = logging.getLogger(__name__)


class STTBackend(ABC):
    """STT 后端抽象基类"""

    @abstractmethod
    async def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        """将 numpy 音频数组转为文字"""
        ...


class FasterWhisperSTT(STTBackend):
    """本地 faster-whisper 后端（基于 CTranslate2，速度快）"""

    def __init__(self, config: STTConfig) -> None:
        from faster_whisper import WhisperModel

        fw = config.faster_whisper
        logger.info(
            f"加载 faster-whisper 模型: {fw.model_size} "
            f"(device={fw.device}, compute={fw.compute_type})"
        )
        self.model = WhisperModel(
            fw.model_size,
            device=fw.device,
            compute_type=fw.compute_type,
        )
        self.language = fw.language

    async def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        return await asyncio.to_thread(self._transcribe_sync, audio)

    def _transcribe_sync(self, audio: np.ndarray) -> str:
        # faster-whisper 需要 float32 单声道
        if audio.ndim > 1:
            audio = audio[:, 0]
        audio = audio.astype(np.float32)

        segments, _info = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        text = " ".join(seg.text.strip() for seg in segments)
        if text:
            logger.debug(f"STT(faster-whisper): {text}")
        return text


class OpenAIWhisperSTT(STTBackend):
    """云端 OpenAI Whisper API 后端"""

    def __init__(self, config: STTConfig, api_config: APIConfig) -> None:
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(
            base_url=api_config.base_url,
            api_key=api_config.api_key,
        )
        self.model = config.openai_whisper.model
        self.language = config.openai_whisper.language

    async def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        import soundfile as sf

        # 转为 WAV 字节流
        buffer = io.BytesIO()
        if audio.ndim > 1:
            audio = audio[:, 0]
        sf.write(buffer, audio, sample_rate, format="WAV")
        buffer.seek(0)
        buffer.name = "audio.wav"

        transcript = await self.client.audio.transcriptions.create(
            model=self.model,
            file=buffer,
            language=self.language,
        )
        text = transcript.text.strip()
        if text:
            logger.debug(f"STT(openai): {text}")
        return text


def create_stt(config: STTConfig, api_config: APIConfig) -> STTBackend:
    """工厂函数：根据配置创建 STT 后端"""
    if config.backend == "faster-whisper":
        return FasterWhisperSTT(config)
    elif config.backend == "openai":
        return OpenAIWhisperSTT(config, api_config)
    raise ValueError(f"未知的 STT 后端: {config.backend}")
