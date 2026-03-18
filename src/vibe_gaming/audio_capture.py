"""麦克风录音模块 - sounddevice 线程回调 + 能量 VAD"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque

import numpy as np
import sounddevice as sd

from .config import AudioConfig

logger = logging.getLogger(__name__)


class AudioCapture:
    """
    在后台线程中持续录音。
    通过能量阈值检测语音活动(VAD)，将完整语音片段
    通过 asyncio.Queue 传递给 STT 模块。
    """

    BLOCK_SIZE = 1024  # 每次回调的采样帧数

    def __init__(
        self,
        config: AudioConfig,
        audio_queue: asyncio.Queue,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.config = config
        self.audio_queue = audio_queue
        self.loop = loop
        self._running = False
        self._thread: threading.Thread | None = None

        # VAD 状态
        self._is_speaking = False
        self._silence_frames = 0
        self._speech_buffer: list[np.ndarray] = []
        # 预缓冲: 保留说话前 ~0.3s 音频，避免截断开头
        pre_buffer_frames = int(0.3 * config.sample_rate / self.BLOCK_SIZE)
        self._pre_buffer: deque[np.ndarray] = deque(maxlen=max(pre_buffer_frames, 1))

    def start(self) -> None:
        """启动录音线程"""
        self._running = True
        self._thread = threading.Thread(target=self._record_loop, daemon=True, name="audio-capture")
        self._thread.start()
        logger.info(
            f"音频采集启动 | 设备={self.config.input_device or '默认'} "
            f"| 采样率={self.config.sample_rate} | VAD={'开' if self.config.vad.enabled else '关'}"
        )

    def stop(self) -> None:
        """停止录音"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _record_loop(self) -> None:
        """线程主函数：打开音频流并持续录音"""

        def callback(indata: np.ndarray, frames: int, time_info: object, status: sd.CallbackFlags) -> None:
            if status:
                logger.warning(f"音频流状态: {status}")
            self._process_frame(indata.copy())

        try:
            with sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype="float32",
                blocksize=self.BLOCK_SIZE,
                device=self.config.input_device,
                callback=callback,
            ):
                while self._running:
                    sd.sleep(100)
        except Exception as e:
            logger.error(f"音频采集错误: {e}")

    def _process_frame(self, frame: np.ndarray) -> None:
        """处理单个音频帧：VAD 判断 + 语音段收集"""
        energy = float(np.sqrt(np.mean(frame**2))) * 10000

        if not self.config.vad.enabled:
            # VAD 关闭：每 ~3 秒发送一次
            self._speech_buffer.append(frame)
            if len(self._speech_buffer) >= int(self.config.sample_rate * 3 / self.BLOCK_SIZE):
                self._emit_audio()
            return

        if energy > self.config.vad.energy_threshold:
            # 检测到语音
            if not self._is_speaking:
                self._is_speaking = True
                # 把预缓冲中的帧加入，保留说话开头
                self._speech_buffer.extend(self._pre_buffer)
                self._pre_buffer.clear()
            self._silence_frames = 0
            self._speech_buffer.append(frame)
        else:
            # 静音
            if self._is_speaking:
                self._speech_buffer.append(frame)
                self._silence_frames += 1
                silence_sec = self._silence_frames * self.BLOCK_SIZE / self.config.sample_rate
                if silence_sec >= self.config.vad.silence_duration:
                    self._emit_audio()
            else:
                self._pre_buffer.append(frame)

    def _emit_audio(self) -> None:
        """将收集的语音片段发送到 asyncio 队列"""
        if not self._speech_buffer:
            return

        audio_segment = np.concatenate(self._speech_buffer, axis=0)
        duration = len(audio_segment) / self.config.sample_rate

        if duration >= self.config.vad.min_speech_duration:
            logger.debug(f"语音片段: {duration:.1f}s")
            asyncio.run_coroutine_threadsafe(self.audio_queue.put(audio_segment), self.loop)

        self._speech_buffer.clear()
        self._silence_frames = 0
        self._is_speaking = False
