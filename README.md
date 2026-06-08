# 🎬 AI Reel Generator

> Generate AI educational reels using **Groq + Google Gemini + LangGraph + FFmpeg**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Gemini](https://img.shields.io/badge/Gemini-3.1_Flash_Lite-green.svg)](https://ai.google.dev/)

---

## Architecture

```
Topic Input
    │
    ▼
┌─────────────────────────────────────────────────┐
│              LangGraph Pipeline                  │
│                                                 │
│  [research] ──► [script] ──► [tts]             │
│  Tavily/Groq    Gemini       Groq Orpheus       │
│                                │                │
│            [motion_background] ◄──┘            │
│             Local FFmpeg graphics              │
│                   │                             │
│                          [render] ──► [done]     │
│              SRT file      MoviePy + FFmpeg      │
└─────────────────────────────────────────────────┘
    │
    ▼
output/reel_topic_name.mp4  (1080×1920, 9:16)
```

---

## Quick Start

### 1. Install dependencies

```bash
# Install FFmpeg (required)
sudo apt install ffmpeg          # Ubuntu/Debian
brew install ffmpeg              # macOS

# Install uv (https://docs.astral.sh/uv/)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create env + install deps from pyproject.toml
uv sync

# Optional: install MoviePy for the full motion-graphics renderer
uv sync --extra motion
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env and fill in your keys
```

Required keys:
| Key | Where to get |
|-----|-------------|
| `GOOGLE_API_KEY` | https://aistudio.google.com/app/apikey |
| `GROQ_API_KEY` | https://console.groq.com/keys |
| `TAVILY_API_KEY` | https://tavily.com (optional, free tier available) |

Optional model settings (already set in `.env.example` defaults):
- `GEMINI_MODEL=gemini-3.1-flash-lite-preview`
- `GROQ_RESEARCH_MODEL=groq/compound-mini`
- `GROQ_SCRIPT_MODEL=openai/gpt-oss-120b`
- `GROQ_TTS_MODEL=canopylabs/orpheus-v1-english`
- `GEMINI_STT_MODEL=gemini-2.5-flash-preview`

Bangla/Bengali narration uses Microsoft Edge TTS by default with `bn-BD-PradeepNeural`, then falls back to Gemini TTS and local Windows narration if needed. English narration still uses Groq Orpheus first.

Latest news settings:
- `LATEST_NEWS_QUERY=top latest breaking news today from reliable news outlets`
- `LATEST_NEWS_COUNTRY=` optional Tavily country filter
- `LATEST_NEWS_MAX_RESULTS=10`

Latest-news mode chooses exactly one story before scripting. It uses Tavily news search when available, Groq to select the best single topic when configured, then the existing research, TTS, image slideshow, motion, FFmpeg, and thumbnail pipeline.

### 3. Generate your first reel

```bash
# CLI
uv run main.py generate --topic "How AI will replace jobs" --style viral --duration 30

# Force the full hybrid renderer
uv run main.py generate --topic "Top 5 AI tools for designers" --style educational --duration 30 --renderer hybrid

# Different styles
uv run main.py generate --topic "5 Python tricks" --style educational --duration 45
uv run main.py generate --topic "My startup failure story" --style storytelling --duration 60

# Bangla history reel: Bangla topic → Bangla script text → Edge TTS audio → image slideshow
uv run main.py generate --topic "বাংলাদেশের স্বাধীনতার ইতিহাস" --style history --duration 45 --image-source tavily

# Use Tavily Image slideshow background (uses Tavily API key)
uv run main.py generate --topic "Bangla Islamic history" --style educational --duration 45 --language bangla --image-source tavily

# Latest-news reel: auto-pick ONE current story, research it, narrate it, fetch images, and render video
uv run main.py news --query "top latest breaking news today" --duration 30 --image-source auto

# Or enable latest-news discovery from the normal generate command
uv run main.py generate --topic "latest technology news" --style news --latest-news --duration 30
```

---

## Web UI

Start the Streamlit app:

```bash
uv run main.py serve
```

Then visit:

```text
http://localhost:8501
```

The UI supports three input modes:

| Mode | What you provide | What the app does |
|------|------------------|-------------------|
| Topic | A topic or latest-news query | Researches/scripts when API keys exist, otherwise uses a simple local script template |
| Script | A complete narration script | Skips research/script generation, creates narration from your script, fetches images, and renders until the audio ends |
| Audio | A narration audio file and its script/transcript | Skips research/script generation, uses AI to extract image-search keywords from your script/transcript, and renders until the uploaded audio ends |

Generated videos can be previewed in the browser and downloaded from the UI. Uploaded narration files are capped by `REEL_UPLOAD_MAX_MB` in `.env`.

Turn on `Prefer AI images` in the UI to bias Google/Tavily image searches toward AI-generated vertical digital-art backgrounds.

### Free Run Options

- Free locally: run `uv run main.py serve`, choose `Script` or `Audio`, and use your own narration content.
- Free-ish public demos: this Docker/Streamlit app can be adapted for Hugging Face Spaces, Render, or Google Cloud Run. Check each provider's current CPU, memory, sleep, and billing limits before hosting long video jobs.

---

## Advanced: Director Agent

Use the multi-agent version that self-critiques and improves scripts:

```python
from agents import run_director_agent

result = run_director_agent(
    topic="How AI is replacing graphic designers",
    style="viral",
    duration=30,
)
print(result)
# {
#   "hook": "Your design job is already obsolete.",
#   "script": "Midjourney just crossed 100 million users...",
#   "caption": "The creative industry will never be the same.",
#   "hashtags": ["AIart", "DesignersOfInstagram", "fyp", ...],
#   "cta": "Follow before this blows up",
#   "video_query": "futuristic digital art creation"
# }
```

---

## Reel Styles

| Style | Best for | Hook type |
|-------|----------|-----------|
| `viral` | Social media growth | Shock / controversy |
| `educational` | Authority building | Surprising fact |
| `storytelling` | Personal brand | Emotional tension |
| `history` | Historical explainers | Documentary curiosity |

---

## Docker

```bash
docker build -t ai-reel-generator .
docker run -p 8501:8501 --env-file .env ai-reel-generator
```

---

## Project Structure

```
ai_reel_generator/
├── main.py          ← CLI entry point
├── streamlit_app.py ← Streamlit web UI
├── graph.py         ← LangGraph pipeline
├── nodes.py         ← Individual pipeline nodes
├── motion_graphics.py ← MoviePy + FFmpeg renderer
├── agents.py        ← Multi-agent Director
├── state.py         ← Shared state schema
├── requirements.txt
├── Dockerfile
├── .env.example
└── output/          ← Generated reels
```

---

## Render Modes

The render stage supports three modes:

| Mode | What it does |
|------|--------------|
| `auto` | Try `MoviePy + FFmpeg`, then fall back to FFmpeg-only if MoviePy is missing |
| `hybrid` | Require the local motion-graphics renderer and fail if `moviepy` is not installed |
| `ffmpeg` | Use the legacy FFmpeg-only composition path |

Set it with `--renderer hybrid` on the CLI, choose it in Streamlit, or set `REEL_RENDERER=hybrid` in `.env`.

---

## Image Slideshow Backgrounds (Google or Tavily)

Option A: Google Custom Search Engine (CSE)

- `GOOGLE_CSE_API_KEY`
- `GOOGLE_CSE_CX`

Option B: Tavily (uses your existing `TAVILY_API_KEY`)

Then choose the image source:

```bash
uv run main.py generate --topic "Bangla Islamic history" --language bangla --image-source tavily
```

Notes:
- Each slideshow image gets a five-second smoothstep-eased Ken Burns-style shot.
- Photo handoffs alternate soft fades and directional transitions.
- `REEL_IMAGE_SECONDS=5` controls the shot length.
- `REEL_IMAGE_TRANSITION_SECONDS=0.8` controls transition duration.
- Subtitles and generated segment text are off by default: `REEL_BURN_SUBTITLES=false`, `REEL_TEXT_OVERLAYS=false`.
- Ensure you have rights to use any images returned by the search provider.

---

## Visual Style

The default educational template now uses:

- A locally generated abstract motion background instead of stock video
- Voice-first video without burned subtitles by default
- Voice-first pacing for explainer reels

---

## SaaS Extension Ideas

- **Blog → Reel**: Paste a URL, auto-generate reel from article
- **Tweet → Reel**: Turn viral tweets into video content
- **Auto-posting**: Schedule reels to Instagram/TikTok via API
- **Batch generation**: Generate 30 reels in one night
- **A/B testing**: Generate 3 variations, post the best-performing one

---

## Upgrade Path

| Feature | Free | Premium |
|---------|------|---------|
| TTS Voice | Gemini TTS | Custom voice pipeline |
| Background | Local motion graphics | Custom design system |
| Subtitles | Minimal SRT styling | Whisper auto-sync |
| Posting | Manual | Instagram/TikTok API |
