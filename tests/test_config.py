"""配置系统测试"""

import os
import tempfile
from pathlib import Path

import yaml

from vibe_gaming.config import AppConfig, load_config


def test_default_config():
    """默认配置应能正常创建"""
    config = AppConfig()
    assert config.api.model == "gpt-4o"
    assert config.stt.backend == "faster-whisper"
    assert config.tts.backend == "edge-tts"
    assert config.screen_capture.interval == 5.0
    assert config.audio.sample_rate == 16000


def test_load_config_from_yaml():
    """从 YAML 文件加载配置"""
    data = {
        "api": {"model": "gpt-4o-mini", "max_tokens": 150},
        "screen_capture": {"interval": 10.0, "enabled": False},
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        yaml.dump(data, f)
        f.flush()
        config = load_config(f.name)

    os.unlink(f.name)
    assert config.api.model == "gpt-4o-mini"
    assert config.api.max_tokens == 150
    assert config.screen_capture.interval == 10.0
    assert config.screen_capture.enabled is False
    # 未指定的字段保持默认
    assert config.tts.backend == "edge-tts"


def test_env_var_resolution():
    """${ENV_VAR} 语法应从环境变量解析"""
    os.environ["TEST_VIBE_KEY"] = "my-secret-key"
    data = {"api": {"api_key": "${TEST_VIBE_KEY}"}}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        yaml.dump(data, f)
        f.flush()
        config = load_config(f.name)

    os.unlink(f.name)
    del os.environ["TEST_VIBE_KEY"]
    assert config.api.api_key == "my-secret-key"


def test_missing_config_file_uses_defaults():
    """配置文件不存在时使用全部默认值"""
    config = load_config("nonexistent.yaml")
    assert config.api.model == "gpt-4o"


def test_persona_system_prompt_file():
    """从外部文件加载 system_prompt"""
    prompt_content = {"system_prompt": "你是一个测试人格。"}
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as prompt_file:
        yaml.dump(prompt_content, prompt_file)
        prompt_path = prompt_file.name

    data = {"persona": {"system_prompt_file": prompt_path}}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8") as f:
        yaml.dump(data, f)
        config_path = f.name

    config = load_config(config_path)
    os.unlink(prompt_path)
    os.unlink(config_path)
    assert config.persona.system_prompt == "你是一个测试人格。"
