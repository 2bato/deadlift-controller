# Deadlift Controller

Control your keyboard with deadlifts using MediaPipe pose detection.

**Stand up (lockout) → spacebar held** · **Bend down → spacebar released**

## How It Works

A webcam tracks your body using MediaPipe's pose landmarker. The extension ratio (torso length relative to total height) determines whether you're standing or bent over. When you lock out at the top of a deadlift, it holds the spacebar.

## Setup

```bash
uv sync
uv run main.py
```

Press `q` to quit.

## Requirements

- Python 3.11+
- Webcam
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
