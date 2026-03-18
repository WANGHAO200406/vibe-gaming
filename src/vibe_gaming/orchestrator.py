"""管道编排器 - 连接所有模块，管理并发数据流"""

from __future__ import annotations

import asyncio
import logging

from .ai_engine import AIEngine
from .audio_capture import AudioCapture
from .audio_playback import AudioPlayback
from .config import AppConfig
from .screen_capture import ScreenCapture
from .stt import create_stt
from .tts import create_tts

logger = logging.getLogger(__name__)

# 句末标点符号，用于流式分句
_SENTENCE_DELIMITERS = set("。！？.!?\n")


class Orchestrator:
    """
    核心编排器，管理以下并发管道：

    管道 1: AudioCapture(线程) → audio_queue → STT处理器 → text_queue
    管道 2: ScreenCapture(asyncio) → image_queue → AI引擎上下文
    管道 3: AI处理器: text_queue → AI调用(含截图) → response_queue
    管道 4: TTS处理器: response_queue → TTS合成 → 音频播放
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config

        # 异步队列
        self.audio_queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        self.image_queue: asyncio.Queue = asyncio.Queue(maxsize=5)
        self.text_queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        self.response_queue: asyncio.Queue = asyncio.Queue(maxsize=20)

        # 模块实例
        self._stt = create_stt(config.stt, config.api)
        self._ai_engine = AIEngine(config.api, config.persona, config.conversation)
        self._tts = create_tts(config.tts, config.api)
        self._playback = AudioPlayback()

        # 延迟初始化（需要 event loop）
        self._audio_capture: AudioCapture | None = None
        self._screen_capture: ScreenCapture | None = None

        self._tasks: list[asyncio.Task] = []
        self._running = False

    async def start(self) -> None:
        """启动所有并发管道"""
        self._running = True
        loop = asyncio.get_running_loop()

        # 初始化录音模块
        self._audio_capture = AudioCapture(self.config.audio, self.audio_queue, loop)
        self._screen_capture = ScreenCapture(self.config.screen_capture, self.image_queue)

        # 启动录音线程
        self._audio_capture.start()

        # 启动 asyncio 并发任务
        self._tasks = [
            asyncio.create_task(self._screen_capture.start(), name="screen_capture"),
            asyncio.create_task(self._stt_processor(), name="stt_processor"),
            asyncio.create_task(self._image_consumer(), name="image_consumer"),
            asyncio.create_task(self._ai_processor(), name="ai_processor"),
            asyncio.create_task(self._tts_processor(), name="tts_processor"),
        ]

        logger.info("=" * 50)
        logger.info("  Vibe Gaming 已启动！对着麦克风说话吧")
        logger.info("  按 Ctrl+C 退出")
        logger.info("=" * 50)

        try:
            await asyncio.gather(*self._tasks)
        except asyncio.CancelledError:
            pass

    async def stop(self) -> None:
        """优雅关闭所有管道"""
        logger.info("正在关闭 Vibe Gaming...")
        self._running = False

        if self._audio_capture:
            self._audio_capture.stop()
        if self._screen_capture:
            self._screen_capture.stop()

        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

        self._playback.stop()
        logger.info("已关闭")

    # ---- 管道处理器 ----

    async def _stt_processor(self) -> None:
        """管道 1: 音频 → STT → 文本队列"""
        while self._running:
            try:
                audio_segment = await self.audio_queue.get()
                text = await self._stt.transcribe(audio_segment, self.config.audio.sample_rate)
                if text.strip():
                    logger.info(f"[你说]: {text}")
                    await self.text_queue.put(text)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"STT 失败: {e}")

    async def _image_consumer(self) -> None:
        """管道 2: 截图 → AI 引擎上下文"""
        while self._running:
            try:
                image_b64 = await self.image_queue.get()
                self._ai_engine.add_image(image_b64)
                logger.debug("新截图已加入 AI 上下文")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"图片处理失败: {e}")

    async def _ai_processor(self) -> None:
        """管道 3: 用户文本 → AI 调用 → 回复队列（支持流式分句）"""
        while self._running:
            try:
                user_text = await self.text_queue.get()

                if self.config.api.streaming:
                    await self._stream_ai_response(user_text)
                else:
                    reply = await self._ai_engine.chat(user_text)
                    if reply.strip():
                        await self.response_queue.put(reply)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"AI 调用失败: {e}")

    async def _stream_ai_response(self, user_text: str) -> None:
        """流式处理 AI 响应：按句分段送 TTS"""
        sentence_buffer = ""
        async for chunk in self._ai_engine.chat_stream(user_text):
            sentence_buffer += chunk
            # 检查是否有完整句子
            while True:
                split_pos = -1
                for i, ch in enumerate(sentence_buffer):
                    if ch in _SENTENCE_DELIMITERS:
                        split_pos = i
                        break
                if split_pos < 0:
                    break
                sentence = sentence_buffer[: split_pos + 1].strip()
                sentence_buffer = sentence_buffer[split_pos + 1 :]
                if sentence:
                    await self.response_queue.put(sentence)

        # 发送剩余内容
        if sentence_buffer.strip():
            await self.response_queue.put(sentence_buffer.strip())

    async def _tts_processor(self) -> None:
        """管道 4: AI 回复 → TTS → 播放"""
        while self._running:
            try:
                text = await self.response_queue.get()
                logger.info(f"[AI 说]: {text}")
                audio_bytes = await self._tts.synthesize(text)
                if audio_bytes:
                    await self._playback.play(audio_bytes)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"TTS/播放失败: {e}")
