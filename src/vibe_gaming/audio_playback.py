"""音频播放模块 - 使用 pygame.mixer 播放 MP3 音频字节"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import time

logger = logging.getLogger(__name__)

# pygame 初始化较慢且会打印信息，延迟到首次使用
_mixer_initialized = False


def _ensure_mixer() -> None:
    global _mixer_initialized
    if not _mixer_initialized:
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame

        pygame.mixer.init(frequency=24000)
        _mixer_initialized = True


class AudioPlayback:
    """播放 MP3 音频字节，支持排队串行播放"""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

    async def play(self, audio_bytes: bytes) -> None:
        """播放 MP3 音频字节，等待播放完成。多次调用会串行排队。"""
        if not audio_bytes:
            return
        async with self._lock:
            await asyncio.to_thread(self._play_sync, audio_bytes)

    def _play_sync(self, audio_bytes: bytes) -> None:
        _ensure_mixer()
        import pygame

        tmp_path = os.path.join(tempfile.gettempdir(), "vibe_gaming_tts.mp3")
        with open(tmp_path, "wb") as f:
            f.write(audio_bytes)

        try:
            pygame.mixer.music.load(tmp_path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.05)
        except Exception as e:
            logger.error(f"播放失败: {e}")
        finally:
            pygame.mixer.music.unload()
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def stop(self) -> None:
        """立即停止当前播放"""
        if _mixer_initialized:
            import pygame

            pygame.mixer.music.stop()
