# Vibe Gaming

**AI-powered real-time gaming voice companion — sees your screen, hears your voice, talks back.**

AI 驱动的实时游戏语音伴侣 — 能看到你的游戏画面、听到你说的话、用语音和你交流。

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Features

- **实时语音对话** — 对着麦克风说话，AI 即时用语音回复
- **屏幕感知** — AI 能看到你的游戏画面截图，理解当前局势
- **多种 AI 人格** — 游戏教练 / 闲聊伙伴 / 战术分析师，一键切换
- **低延迟管道** — 流式 AI 响应 + 按句 TTS，实现"边想边说"
- **兼容所有 OpenAI 格式 API** — OpenAI、DeepSeek、本地 Ollama 等
- **完全可配置** — YAML 配置文件，调节一切参数

## Architecture

```
麦克风 ──→ VAD ──→ STT ──→ AI Engine (+ 截图) ──→ TTS ──→ 耳麦
                              ↑
屏幕截图(定时) ───────────────┘
```

所有管道并行运行，通过 asyncio.Queue 解耦：

| 管道 | 说明 |
|------|------|
| Audio Capture | sounddevice 线程录音 + 能量 VAD 语音检测 |
| Screen Capture | mss/dxcam 定时截图 → JPEG → base64 |
| STT | faster-whisper(本地) 或 OpenAI Whisper API(云端) |
| AI Engine | AsyncOpenAI 多模态调用，滑动窗口对话历史 |
| TTS | edge-tts(免费) 或 OpenAI TTS |

## Quick Start

### 1. 安装依赖

```bash
# 推荐使用虚拟环境
python -m venv .venv
.venv\Scripts\activate    # Windows
# source .venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

### 2. 配置 API 密钥

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env，填入你的 API 密钥
# OPENAI_API_KEY=sk-your-key-here
```

### 3. 运行

```bash
python -m vibe_gaming

# 或使用自定义配置
python -m vibe_gaming -c config/default.yaml

# 启用详细日志
python -m vibe_gaming -v
```

### 辅助命令

```bash
# 列出可用音频设备
python -m vibe_gaming --list-devices

# 列出可用 TTS 语音
python -m vibe_gaming --list-voices
```

## Configuration

配置文件位于 `config/default.yaml`，支持以下配置项：

### API 设置

```yaml
api:
  base_url: "https://api.openai.com/v1"   # 兼容 OpenAI 格式的 API 地址
  api_key: "${OPENAI_API_KEY}"             # 支持环境变量
  model: "gpt-4o"                          # 多模态模型
  streaming: true                          # 流式响应
```

**使用其他兼容 API 示例：**

```yaml
# DeepSeek
api:
  base_url: "https://api.deepseek.com/v1"
  model: "deepseek-chat"

# 本地 Ollama
api:
  base_url: "http://localhost:11434/v1"
  api_key: "ollama"
  model: "llava"
```

### AI 人格

内置 3 种预设人格，也可自定义：

```yaml
# 使用预设人格
persona:
  system_prompt_file: "config/personas/coach.yaml"     # 游戏教练
  # system_prompt_file: "config/personas/companion.yaml" # 闲聊伙伴
  # system_prompt_file: "config/personas/analyst.yaml"   # 战术分析师

# 或直接自定义
persona:
  system_prompt: "你是一个LOL高手，擅长分析英雄联盟对局..."
```

### 语音设置

```yaml
audio:
  input_device: null      # null=默认麦克风，或填设备编号
  sample_rate: 16000
  vad:
    energy_threshold: 300  # 语音检测灵敏度（越低越灵敏）
    silence_duration: 1.5  # 停顿多久算说完（秒）

stt:
  backend: "faster-whisper" # 本地识别，或 "openai" 用云端
  faster_whisper:
    model_size: "base"      # tiny/base/small/medium/large-v3

tts:
  backend: "edge-tts"       # 免费，或 "openai"
  edge_tts:
    voice: "zh-CN-YunxiNeural"  # 中文男声
```

### 截图设置

```yaml
screen_capture:
  enabled: true
  interval: 5.0           # 截图间隔（秒）
  monitor: 0              # 显示器编号
  max_dimension: 1280     # 缩放（节省 token）
```

## Project Structure

```
vibe-gaming/
├── src/vibe_gaming/
│   ├── cli.py              # CLI 入口
│   ├── config.py           # 配置系统 (Pydantic + YAML)
│   ├── orchestrator.py     # 管道编排器
│   ├── audio_capture.py    # 麦克风录音 + VAD
│   ├── screen_capture.py   # 屏幕截图
│   ├── stt.py              # 语音转文字
│   ├── ai_engine.py        # 多模态 AI 引擎
│   ├── tts.py              # 文字转语音
│   └── audio_playback.py   # 音频播放
├── config/
│   ├── default.yaml        # 默认配置
│   └── personas/           # AI 人格预设
├── tests/
├── pyproject.toml
└── requirements.txt
```

## Requirements

- Python 3.11+
- Windows 10/11（推荐，屏幕截图最佳支持）
- 麦克风 + 耳机/音箱
- OpenAI 兼容 API 密钥

## Contributing

欢迎贡献！请 fork 本仓库并提交 Pull Request。

```bash
# 安装开发依赖
pip install -e ".[dev]"

# 运行测试
pytest

# 代码检查
ruff check src/
```

## License

[MIT License](LICENSE)
