"""命令行入口"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from .config import load_config
from .orchestrator import Orchestrator
from .utils import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="vibe-gaming",
        description="Vibe Gaming — AI 驱动的实时游戏语音伴侣",
    )
    parser.add_argument(
        "-c",
        "--config",
        default="config/default.yaml",
        help="配置文件路径 (默认: config/default.yaml)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="启用详细日志",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="列出可用音频设备并退出",
    )
    parser.add_argument(
        "--list-voices",
        action="store_true",
        help="列出可用的 edge-tts 语音并退出",
    )
    return parser.parse_args()


def list_audio_devices() -> None:
    import sounddevice as sd

    print("\n可用音频设备：")
    print(sd.query_devices())
    print(f"\n默认输入设备: {sd.default.device[0]}")
    print(f"默认输出设备: {sd.default.device[1]}")


async def list_tts_voices() -> None:
    import edge_tts

    voices = await edge_tts.list_voices()
    print(f"\n可用 edge-tts 语音 (共 {len(voices)} 个)：\n")
    print(f"{'名称':<40s} {'语言':<10s} {'性别'}")
    print("-" * 60)
    for v in voices:
        print(f"{v['ShortName']:<40s} {v['Locale']:<10s} {v['Gender']}")


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    if args.list_devices:
        list_audio_devices()
        return

    if args.list_voices:
        asyncio.run(list_tts_voices())
        return

    # 加载配置
    config = load_config(args.config)

    if not config.api.api_key:
        logger.error(
            "未配置 API 密钥！请在 .env 文件中设置 OPENAI_API_KEY，"
            "或在配置文件中直接填写 api.api_key"
        )
        sys.exit(1)

    logger.info(f"配置已加载: model={config.api.model}, stt={config.stt.backend}, tts={config.tts.backend}")

    orchestrator = Orchestrator(config)

    async def run() -> None:
        try:
            await orchestrator.start()
        except KeyboardInterrupt:
            pass
        finally:
            await orchestrator.stop()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        logger.info("用户中断，退出")
