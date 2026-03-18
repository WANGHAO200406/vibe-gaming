"""多模态 AI 引擎 - 对话管理 + 流式响应"""

from __future__ import annotations

import logging
from collections import deque
from typing import AsyncIterator

from openai import AsyncOpenAI

from .config import APIConfig, ConversationConfig, PersonaConfig

logger = logging.getLogger(__name__)


class AIEngine:
    """
    管理与 AI 模型的交互：
    - 维护滑动窗口对话历史
    - 支持文本 + 图像多模态输入
    - 支持流式输出以降低首字延迟
    """

    def __init__(
        self,
        api_config: APIConfig,
        persona_config: PersonaConfig,
        conversation_config: ConversationConfig,
    ) -> None:
        self.client = AsyncOpenAI(
            base_url=api_config.base_url,
            api_key=api_config.api_key,
        )
        self.model = api_config.model
        self.max_tokens = api_config.max_tokens
        self.temperature = api_config.temperature
        self.streaming = api_config.streaming
        self.system_prompt = persona_config.system_prompt
        self.max_history = conversation_config.max_history
        self.max_images = conversation_config.max_images_in_context

        self._history: deque[dict] = deque(maxlen=self.max_history)
        self._recent_images: deque[str] = deque(maxlen=self.max_images)

    def add_image(self, image_b64: str) -> None:
        """添加新的屏幕截图到上下文"""
        self._recent_images.append(image_b64)

    def _build_messages(self, user_text: str) -> list[dict]:
        """构建完整消息列表：system + history + 当前(文本+图片)"""
        messages: list[dict] = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self._history)

        # 当前用户消息：文本 + 最近截图
        content_parts: list[dict] = [{"type": "text", "text": user_text}]
        for img_b64 in self._recent_images:
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{img_b64}",
                        "detail": "low",
                    },
                }
            )

        messages.append({"role": "user", "content": content_parts})
        return messages

    def _update_history(self, user_text: str, reply: str) -> None:
        """更新对话历史（纯文本，不保存图片以节省 token）"""
        self._history.append({"role": "user", "content": user_text})
        self._history.append({"role": "assistant", "content": reply})

    async def chat(self, user_text: str) -> str:
        """非流式调用，返回完整回复"""
        messages = self._build_messages(user_text)
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        reply = response.choices[0].message.content or ""
        logger.info(f"[AI]: {reply}")
        self._update_history(user_text, reply)
        return reply

    async def chat_stream(self, user_text: str) -> AsyncIterator[str]:
        """流式调用，逐步 yield 文本片段"""
        messages = self._build_messages(user_text)
        full_reply = ""

        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                full_reply += delta.content
                yield delta.content

        logger.info(f"[AI]: {full_reply}")
        self._update_history(user_text, full_reply)

    def clear_history(self) -> None:
        """清空对话历史和截图缓存"""
        self._history.clear()
        self._recent_images.clear()
