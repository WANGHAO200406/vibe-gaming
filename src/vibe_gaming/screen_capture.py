"""屏幕截图模块 - mss / dxcam 后端"""

from __future__ import annotations

import asyncio
import base64
import io
import logging

from PIL import Image

from .config import ScreenCaptureConfig

logger = logging.getLogger(__name__)


class ScreenCapture:
    """定时截图，编码为 base64 JPEG 供 AI 模型使用"""

    def __init__(self, config: ScreenCaptureConfig, image_queue: asyncio.Queue) -> None:
        self.config = config
        self.image_queue = image_queue
        self._running = False

    async def start(self) -> None:
        """启动截图循环（作为 asyncio task 运行）"""
        if not self.config.enabled:
            logger.info("屏幕截图已禁用")
            return
        self._running = True
        logger.info(f"屏幕截图启动 | 间隔={self.config.interval}s | 后端={self.config.backend}")
        while self._running:
            try:
                screenshot_b64 = await asyncio.to_thread(self._capture)
                if screenshot_b64:
                    await self.image_queue.put(screenshot_b64)
                    logger.debug(f"截图完成，base64 长度: {len(screenshot_b64)}")
            except Exception as e:
                logger.error(f"截图失败: {e}")
            await asyncio.sleep(self.config.interval)

    def stop(self) -> None:
        self._running = False

    def _capture(self) -> str | None:
        if self.config.backend == "mss":
            return self._capture_mss()
        elif self.config.backend == "dxcam":
            return self._capture_dxcam()
        return None

    def _capture_mss(self) -> str:
        import mss

        with mss.mss() as sct:
            monitors = sct.monitors
            # mss monitors[0] 是全部屏幕的合集，monitors[1] 是主显示器
            idx = min(self.config.monitor + 1, len(monitors) - 1)
            monitor = monitors[idx]
            sct_img = sct.grab(monitor)
            img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
        return self._encode_image(img)

    def _capture_dxcam(self) -> str:
        import dxcam

        camera = dxcam.create(output_idx=self.config.monitor, output_color="RGB")
        frame = camera.grab()
        if frame is None:
            return ""
        img = Image.fromarray(frame)
        del camera
        return self._encode_image(img)

    def _encode_image(self, img: Image.Image) -> str:
        """缩放 + JPEG 压缩 + base64 编码"""
        max_dim = self.config.max_dimension
        if max(img.size) > max_dim:
            ratio = max_dim / max(img.size)
            new_size = (int(img.width * ratio), int(img.height * ratio))
            img = img.resize(new_size, Image.LANCZOS)

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=self.config.jpeg_quality)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
