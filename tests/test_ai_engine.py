"""AI 引擎测试"""

from vibe_gaming.ai_engine import AIEngine
from vibe_gaming.config import APIConfig, ConversationConfig, PersonaConfig


def test_build_messages_text_only():
    """纯文本消息构建"""
    engine = AIEngine(
        api_config=APIConfig(api_key="test"),
        persona_config=PersonaConfig(system_prompt="你是测试助手"),
        conversation_config=ConversationConfig(),
    )
    messages = engine._build_messages("你好")
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == "你是测试助手"
    assert messages[1]["role"] == "user"
    # 用户消息是 content_parts 列表
    assert messages[1]["content"][0]["type"] == "text"
    assert messages[1]["content"][0]["text"] == "你好"


def test_build_messages_with_images():
    """带图片的消息构建"""
    engine = AIEngine(
        api_config=APIConfig(api_key="test"),
        persona_config=PersonaConfig(),
        conversation_config=ConversationConfig(max_images_in_context=2),
    )
    engine.add_image("base64img1")
    engine.add_image("base64img2")

    messages = engine._build_messages("看看这个")
    user_content = messages[-1]["content"]
    assert len(user_content) == 3  # 1 text + 2 images
    assert user_content[1]["type"] == "image_url"
    assert "base64img1" in user_content[1]["image_url"]["url"]


def test_history_sliding_window():
    """对话历史滑动窗口"""
    engine = AIEngine(
        api_config=APIConfig(api_key="test"),
        persona_config=PersonaConfig(),
        conversation_config=ConversationConfig(max_history=4),
    )
    # 手动加入历史
    engine._update_history("msg1", "reply1")
    engine._update_history("msg2", "reply2")
    engine._update_history("msg3", "reply3")  # 第 3 对会把第 1 对挤出

    assert len(engine._history) == 4  # max_history=4，保留最近 4 条
    assert engine._history[0]["content"] == "msg2"


def test_clear_history():
    """清空历史"""
    engine = AIEngine(
        api_config=APIConfig(api_key="test"),
        persona_config=PersonaConfig(),
        conversation_config=ConversationConfig(),
    )
    engine._update_history("test", "reply")
    engine.add_image("img")
    engine.clear_history()
    assert len(engine._history) == 0
    assert len(engine._recent_images) == 0
