"""pytest 共享 fixtures"""

import pytest

from vibe_gaming.config import AppConfig, load_config


@pytest.fixture
def default_config() -> AppConfig:
    """返回默认配置（不依赖 .env 文件）"""
    config = AppConfig()
    config.api.api_key = "test-key"
    return config
