"""工具函数 - 日志配置等"""

from __future__ import annotations

import logging
import sys


def setup_logging(verbose: bool = False) -> None:
    """配置全局日志格式"""
    level = logging.DEBUG if verbose else logging.INFO

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname).1s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(handler)

    # 降低第三方库的日志级别
    for name in ("httpx", "httpcore", "openai", "urllib3", "pygame"):
        logging.getLogger(name).setLevel(logging.WARNING)
