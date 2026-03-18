"""文字转语音模块 - 支持 edge-tts 和 OpenAI TTS 双后端"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from .config import APIConfig, TTSConfig

logger = logging.getLogger(__name__)


class TTSBackend(ABC):
    """TTS 后端抽象基类"""

    @abstractmethod
    async def synthesize(self, text: str) -> bytes:
        """将文本转为 MP3 音频字节"""
        ...


class EdgeTTSBackend(TTSBackend):
    """免费的 Microsoft Edge TTS 后端"""

    def __init__(self, config: TTSConfig) -> None:
        self.voice = config.edge_tts.voice
        self.rate = config.edge_tts.rate
        self.volume = config.edge_tts.volume

    async def synthesize(self, text: str) -> bytes:
        import edge_tts

        communicate = edge_tts.Communicate(
            text, self.voice, rate=self.rate, volume=self.volume
        )
        audio_data = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_data += chunk["data"]
        logger.debug(f"TTS(edge): 合成 {len(text)} 字 → {len(audio_data)} 字节音频")
        return audio_data


class OpenAITTSBackend(TTSBackend):
    """OpenAI TTS API 后端"""

    def __init__(self, config: TTSConfig, api_config: APIConfig) -> None:
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(
            base_url=api_config.base_url,
            api_key=api_config.api_key,
        )
        self.model = config.openai_tts.model
        self.voice = config.openai_tts.voice
        self.speed = config.openai_tts.speed

    async def synthesize(self, text: str) -> bytes:
        response = await self.client.audio.speech.create(
            model=self.model,
            voice=self.voice,
            input=text,
            speed=self.speed,
            response_format="mp3",
        )
        audio_data = response.content
        logger.debug(f"TTS(openai): 合成 {len(text)} 字 → {len(audio_data)} 字节音频")
        return audio_data


def create_tts(config: TTSConfig, api_config: APIConfig) -> TTSBackend:
    """工厂函数：根据配置创建 TTS 后端"""
    if config.backend == "edge-tts":
        return EdgeTTSBackend(config)
    elif config.backend == "openai":
        return OpenAITTSBackend(config, api_config)
    raise ValueError(f"未知的 TTS 后端: {config.backend}")
