"""
nodes.py — All LangGraph Node Functions

Each function is a node in the graph:
  1. research_node       → Tavily search for topic context
  2. script_node         → Gemini generates hook/script/captions
    3. tts_node            → Gemini TTS converts script to voice
  4. video_search_node   → Pexels API fetches stock video
  5. subtitle_node       → Generates SRT subtitle file
  6. ffmpeg_node         → Merges everything into a final reel
  7. thumbnail_node      → Extracts thumbnail frame
"""

import os
import re
import json
import io
import shutil
import subprocess
import wave
import hashlib
import textwrap
from pathlib import Path

import requests
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from rich.console import Console

from config import settings
from state import ReelState

console = Console()


def _resolve_ffmpeg_executable() -> str | None:
    """Resolve an FFmpeg executable from PATH or a bundled Python package."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# 1. RESEARCH NODE  (Tavily)
# ─────────────────────────────────────────────────────────────

def research_node(state: ReelState) -> ReelState:
    """Search for up-to-date facts about the topic using Tavily."""
    console.print("[bold cyan]🔍 Researching topic with Tavily...[/bold cyan]")

    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

        results = client.search(
            query=state["topic"],
            search_depth="advanced",
            max_results=5,
            include_answer=True,
        )

        search_results = results.get("results", [])
        answer = results.get("answer", "")

        # Build a condensed research summary for Gemini
        summary_parts = [f"Topic: {state['topic']}"]
        if answer:
            summary_parts.append(f"Quick Answer: {answer}")

        for i, r in enumerate(search_results[:3], 1):
            title = r.get("title", "")
            content = r.get("content", "")[:300]
            summary_parts.append(f"[{i}] {title}: {content}")

        summary = "\n".join(summary_parts)

        console.print(f"[green]✓ Found {len(search_results)} research results[/green]")

        return {
            **state,
            "research_results": search_results,
            "research_summary": summary,
            "current_step": "research_done",
        }

    except Exception as e:
        console.print(f"[yellow]⚠ Tavily unavailable ({e}), proceeding without research[/yellow]")
        return {
            **state,
            "research_results": [],
            "research_summary": f"Topic: {state['topic']}",
            "current_step": "research_done",
            "errors": [f"research: {str(e)}"],
        }


# ─────────────────────────────────────────────────────────────
# 2. SCRIPT NODE  (Gemini)
# ─────────────────────────────────────────────────────────────

def script_node(state: ReelState) -> ReelState:
    """Use Gemini to generate hook, script, subtitles, caption, hashtags."""
    console.print("[bold cyan]✍️  Generating script with Gemini...[/bold cyan]")

    client = genai.Client(api_key=settings.google_api_key or os.getenv("GOOGLE_API_KEY"))

    style_instructions = {
        "educational": "Teach clearly, use simple language, add surprising facts.",
        "viral":       "Make it shocking, emotional, create FOMO, be bold.",
        "storytelling": "Tell a mini story with tension and resolution.",
    }
    style_hint = style_instructions.get(state.get("style", "viral"), "")

    prompt = f"""
You are an expert short-form video scriptwriter for Instagram Reels and TikTok.

RESEARCH CONTEXT:
{state.get("research_summary", f"Topic: {state['topic']}")}

TASK: Create a {state.get('duration', 30)}-second reel script.
Style: {state.get('style', 'viral')} — {style_hint}
Language: {state.get('language', 'English')}

OUTPUT FORMAT — respond ONLY with valid JSON, no markdown fences:
{{
  "hook": "First 3-second grabber sentence (max 10 words, must stop the scroll)",
  "script": "Full voiceover script (spoken naturally, ~{state.get('duration', 30) * 2} words)",
  "subtitles": [
    {{"start": 0.0, "end": 3.0, "text": "subtitle line 1"}},
    {{"start": 3.0, "end": 7.0, "text": "subtitle line 2"}}
  ],
  "caption": "Instagram caption (1-2 sentences, engaging)",
  "hashtags": ["hashtag1", "hashtag2", "hashtag3", "hashtag4", "hashtag5"],
  "cta": "Call-to-action line (e.g. Follow for more, Comment below, etc.)",
    "video_query": "3-word Pexels search query for background video (e.g. 'technology future city')",
    "motion_style": "One of: cinematic_drift | punch_zoom | smooth_parallax | energetic_sway | static_lock"
}}

Rules:
- Hook must create instant curiosity or shock
- Script must be conversational, not robotic
- Each subtitle line: max 6 words, punchy
- Include exactly 8-10 hashtags
- video_query must be visual and cinematic
- Choose motion_style that best matches topic energy and style:
    - cinematic_drift: premium, emotional, calm authority
    - punch_zoom: intense, dramatic, high tension reveals
    - smooth_parallax: clean educational explainers
    - energetic_sway: fast, youthful, trend-heavy viral content
    - static_lock: only when topic is very serious/minimal
"""

    response = client.models.generate_content(model=settings.gemini_model, contents=prompt)
    raw = (response.text or "").strip()

    # Clean JSON from possible markdown wrapping
    raw = re.sub(r"^```json\s*", "", raw)
    raw = re.sub(r"^```\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    data = json.loads(raw)

    console.print(f"[green]✓ Hook: {data['hook'][:60]}...[/green]")

    return {
        **state,
        "hook": data["hook"],
        "script": data["script"],
        "subtitles": data.get("subtitles", []),
        "caption": data["caption"],
        "hashtags": data.get("hashtags", []),
        "cta": data.get("cta", "Follow for more!"),
        "video_query": data.get("video_query", state["topic"]),
        "motion_style": data.get("motion_style", ""),
        "current_step": "script_done",
    }


def _pick_motion_style(state: ReelState) -> str:
    """Pick the motion style from AI output, with deterministic fallback by reel style."""
    ai_motion = (state.get("motion_style") or "").strip().lower()
    allowed = {
        "cinematic_drift",
        "punch_zoom",
        "smooth_parallax",
        "energetic_sway",
        "static_lock",
    }
    if ai_motion in allowed:
        return ai_motion

    fallback_by_style = {
        "educational": "smooth_parallax",
        "viral": "energetic_sway",
        "storytelling": "cinematic_drift",
    }
    return fallback_by_style.get((state.get("style") or "").lower(), "cinematic_drift")


def _build_background_motion_filter(width: int, height: int, motion_style: str, motion_seed: int) -> str:
    """Create the background motion filter chain based on selected style."""
    if motion_style == "static_lock":
        return f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"

    # Deterministic per-topic variation to avoid identical feel across reels.
    s1 = 0.18 + (motion_seed % 13) / 100.0
    s2 = 0.24 + (motion_seed % 17) / 100.0

    if motion_style == "punch_zoom":
        zoom = 1.18 + (motion_seed % 4) * 0.01
        pan_x = 44 + (motion_seed % 12)
        pan_y = 84 + (motion_seed % 10)
    elif motion_style == "smooth_parallax":
        zoom = 1.08 + (motion_seed % 3) * 0.01
        pan_x = 22 + (motion_seed % 8)
        pan_y = 38 + (motion_seed % 8)
    elif motion_style == "energetic_sway":
        zoom = 1.14 + (motion_seed % 5) * 0.01
        pan_x = 58 + (motion_seed % 16)
        pan_y = 96 + (motion_seed % 14)
    else:  # cinematic_drift
        zoom = 1.10 + (motion_seed % 4) * 0.01
        pan_x = 34 + (motion_seed % 10)
        pan_y = 64 + (motion_seed % 12)

    return (
        f"scale='ceil(iw*max({width}/iw\\,{height}/ih)*{zoom}/2)*2'"
        f":'ceil(ih*max({width}/iw\\,{height}/ih)*{zoom}/2)*2',"
        f"crop={width}:{height}:"
        f"x='(in_w-out_w)/2+{pan_x}*sin(t*{s2:.2f})':"
        f"y='(in_h-out_h)/2+{pan_y}*sin(t*{s1:.2f})'"
    )


def _fit_caption_text(text: str, max_chars: int = 26, max_lines: int = 2) -> str:
    """Wrap subtitle/hook text so it fits a vertical frame without overflowing."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return ""

    lines = textwrap.wrap(
        clean,
        width=max_chars,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if not lines:
        return clean

    if len(lines) > max_lines:
        head = lines[:max_lines - 1]
        tail_words = " ".join(lines[max_lines - 1:]).split()
        last = ""
        for w in tail_words:
            candidate = f"{last} {w}".strip()
            if len(candidate) <= max_chars:
                last = candidate
            else:
                break
        if len(" ".join(lines[max_lines - 1:])) > len(last):
            if len(last) >= max_chars - 1:
                last = last[: max_chars - 1].rstrip()
            last += "…"
        lines = head + [last]

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# 3. TTS NODE  (Gemini TTS)
# ─────────────────────────────────────────────────────────────

def tts_node(state: ReelState) -> ReelState:
    """Convert the script to voice audio (WAV) using Gemini TTS."""
    console.print("[bold cyan]🎙️  Converting script to voice...[/bold cyan]")

    output_dir = Path(os.getenv("OUTPUT_DIR", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    voice_path = str(output_dir / "voice.wav")

    # Combine hook + script + CTA for the full voiceover
    full_script = f"{state['hook']}. {state['script']} {state['cta']}"

    client = genai.Client(api_key=settings.google_api_key or os.getenv("GOOGLE_API_KEY"))

    try:
        response = client.models.generate_content(
            model=settings.gemini_tts_model,
            contents=full_script,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=settings.gemini_tts_voice,
                        )
                    )
                ),
            ),
        )
    except genai_errors.APIError as e:
        console.print(f"[red]✗ Gemini TTS failed: {e}[/red]")
        return {
            **state,
            "errors": [f"tts: {str(e)}"],
            "current_step": "tts_failed",
        }

    audio_bytes = _extract_wav_from_response(response)
    with open(voice_path, "wb") as f:
        f.write(audio_bytes)

    console.print(f"[green]✓ Voice saved → {voice_path}[/green]")

    return {
        **state,
        "voice_audio_path": voice_path,
        "current_step": "tts_done",
    }


def _extract_wav_from_response(response) -> bytes:
    """Extract or convert Gemini audio output to WAV bytes."""
    if not response.candidates:
        raise RuntimeError("Gemini returned no TTS candidates")

    candidate = response.candidates[0]
    if not candidate.content or not candidate.content.parts:
        raise RuntimeError("Gemini returned no audio content")

    for part in candidate.content.parts:
        if not part.inline_data or not part.inline_data.data:
            continue
        mime_type = part.inline_data.mime_type
        raw_audio = part.inline_data.data
        if mime_type and mime_type.startswith("audio/wav"):
            return raw_audio
        return _pcm_to_wav(raw_audio, _sample_rate_from_mime_type(mime_type))

    raise RuntimeError("Gemini returned no audio data")


def _pcm_to_wav(audio_bytes: bytes, sample_rate: int) -> bytes:
    """Wrap raw 16-bit mono PCM bytes into a WAV container."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_bytes)
    return buffer.getvalue()


def _sample_rate_from_mime_type(mime_type: str | None) -> int:
    """Extract audio sample rate from MIME metadata when provided."""
    if not mime_type:
        return settings.gemini_tts_sample_rate

    for part in mime_type.split(";"):
        name, _, value = part.strip().partition("=")
        if name.lower() == "rate":
            try:
                return int(value)
            except ValueError:
                break

    return settings.gemini_tts_sample_rate


# ─────────────────────────────────────────────────────────────
# 4. VIDEO SEARCH NODE  (Pexels)
# ─────────────────────────────────────────────────────────────

def video_search_node(state: ReelState) -> ReelState:
    """Download a stock background video from Pexels."""
    console.print("[bold cyan]🎬 Fetching stock video from Pexels...[/bold cyan]")

    output_dir = Path(os.getenv("OUTPUT_DIR", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = str(output_dir / "background.mp4")

    pexels_key = os.getenv("PEXELS_API_KEY", "")

    if not pexels_key:
        # Use a local placeholder if no API key
        console.print("[yellow]⚠ No Pexels API key — using placeholder background[/yellow]")
        _create_placeholder_video(video_path)
        return {**state, "background_video_path": video_path, "current_step": "video_done"}

    try:
        query = state.get("video_query", state["topic"])
        headers = {"Authorization": pexels_key}
        params = {"query": query, "per_page": 5, "orientation": "portrait", "size": "medium"}

        resp = requests.get("https://api.pexels.com/videos/search", headers=headers, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        videos = data.get("videos", [])
        if not videos:
            raise ValueError("No videos found for query")

        # Pick the best vertical video file
        video_files = videos[0].get("video_files", [])
        best = next(
            (f for f in video_files if f.get("quality") in ["hd", "sd"] and f.get("height", 0) >= 720),
            video_files[0] if video_files else None,
        )

        if not best:
            raise ValueError("No suitable video file found")

        # Download
        dl = requests.get(best["link"], stream=True, timeout=60)
        with open(video_path, "wb") as f:
            for chunk in dl.iter_content(chunk_size=8192):
                f.write(chunk)

        console.print(f"[green]✓ Background video saved → {video_path}[/green]")

    except Exception as e:
        console.print(f"[yellow]⚠ Pexels failed ({e}) — using placeholder[/yellow]")
        _create_placeholder_video(video_path)

    return {
        **state,
        "background_video_path": video_path,
        "current_step": "video_done",
    }


def _create_placeholder_video(path: str):
    """Create a simple black placeholder video using FFmpeg."""
    ffmpeg_bin = _resolve_ffmpeg_executable()
    if not ffmpeg_bin:
        return

    cmd = [
        ffmpeg_bin, "-y",
        "-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=30",
        "-t", "60",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        path
    ]
    subprocess.run(cmd, capture_output=True)


# ─────────────────────────────────────────────────────────────
# 5. SUBTITLE NODE
# ─────────────────────────────────────────────────────────────

def subtitle_node(state: ReelState) -> ReelState:
    """Generate an SRT subtitle file from Gemini's subtitle data."""
    console.print("[bold cyan]📝 Generating subtitle file...[/bold cyan]")

    output_dir = Path(os.getenv("OUTPUT_DIR", "./output"))
    srt_path = str(output_dir / "subtitles.srt")
    sub_max_chars = int(os.getenv("REEL_SUB_MAX_CHARS", "24"))
    sub_max_lines = int(os.getenv("REEL_SUB_MAX_LINES", "2"))

    subtitles = state.get("subtitles", [])

    if not subtitles:
        # Auto-generate from script with even timing
        script = f"{state['hook']}. {state['script']}"
        words = script.split()
        chunk_size = 5
        chunks = [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
        duration = state.get("duration", 30)
        per_chunk = duration / max(len(chunks), 1)

        subtitles = []
        for i, chunk in enumerate(chunks):
            subtitles.append({
                "start": i * per_chunk,
                "end": (i + 1) * per_chunk,
                "text": chunk,
            })

    def seconds_to_srt_time(s: float) -> str:
        h = int(s // 3600)
        m = int((s % 3600) // 60)
        sec = int(s % 60)
        ms = int((s % 1) * 1000)
        return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"

    srt_content = ""
    for i, sub in enumerate(subtitles, 1):
        start = seconds_to_srt_time(sub["start"])
        end = seconds_to_srt_time(sub["end"])
        text = _fit_caption_text(sub.get("text", ""), max_chars=sub_max_chars, max_lines=sub_max_lines)
        srt_content += f"{i}\n{start} --> {end}\n{text}\n\n"

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt_content)

    console.print(f"[green]✓ SRT file saved → {srt_path}[/green]")

    return {
        **state,
        "srt_path": srt_path,
        "current_step": "subtitle_done",
    }


# ─────────────────────────────────────────────────────────────
# 6. FFMPEG NODE
# ─────────────────────────────────────────────────────────────

def ffmpeg_node(state: ReelState) -> ReelState:
    """
    Merge background video + voiceover + subtitles + optional music
    into a final vertical reel (1080x1920, 9:16).
    """
    console.print("[bold cyan]🎬 Compositing reel with FFmpeg...[/bold cyan]")

    output_dir = Path(os.getenv("OUTPUT_DIR", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    topic_slug = re.sub(r"[^a-z0-9]+", "_", state["topic"].lower())[:30]
    output_path = str(output_dir / f"reel_{topic_slug}.mp4")

    bg_video    = state.get("background_video_path", "")
    voice_audio = state.get("voice_audio_path", "")
    srt_path    = state.get("srt_path", "")
    music_path  = state.get("music_path", "")
    duration    = state.get("duration", 30)

    width  = int(os.getenv("REEL_WIDTH", 1080))
    height = int(os.getenv("REEL_HEIGHT", 1920))
    fps    = int(os.getenv("REEL_FPS", 30))

    # ── Build FFmpeg filter graph ─────────────────────────────
    motion_style = _pick_motion_style(state)
    seed_text = f"{state.get('topic', '')}|{state.get('style', '')}|{motion_style}"
    motion_seed = int(hashlib.md5(seed_text.encode("utf-8")).hexdigest()[:8], 16)

    vf = _build_background_motion_filter(width, height, motion_style, motion_seed)

    # Add an animated hook title in the first few seconds.
    hook_text = (state.get("hook") or "").replace("\n", " ").strip()
    if hook_text:
        hook_max_chars = int(os.getenv("REEL_HOOK_MAX_CHARS", "18"))
        hook_max_lines = int(os.getenv("REEL_HOOK_MAX_LINES", "2"))
        hook_font = os.getenv("REEL_HOOK_FONT", "Arial")
        hook_font_size = int(os.getenv("REEL_HOOK_FONT_SIZE", "72"))

        hook_text = _fit_caption_text(hook_text, max_chars=hook_max_chars, max_lines=hook_max_lines)
        hook_text = (
            hook_text
            .replace("\\", r"\\")
            .replace(":", r"\:")
            .replace("'", r"\'")
            .replace("%", r"\%")
            .replace("\n", r"\n")
        )
        hook_font = hook_font.replace("'", "")

        # Smooth fade in/out via alpha and a gentle upward slide via y-expression.
        vf += (
            f",drawtext=text='{hook_text}'"
            f":font='{hook_font}'"
            f":fontsize={hook_font_size}"
            f":fontcolor=white"
            f":borderw=4"
            f":bordercolor=black@0.75"
            f":x='(w-text_w)/2'"
            f":y='h*0.22-40+70*exp(-2.8*t)'"
            f":alpha='if(lt(t,0.35),t/0.35,if(lt(t,3.2),1,if(lt(t,4.0),(4.0-t)/0.8,0)))'"
            f":enable='between(t,0,4.0)'"
        )

    # Add subtitles if available
    if srt_path and Path(srt_path).exists():
        sub_font = os.getenv("REEL_SUB_FONT", "Montserrat")
        sub_size = int(os.getenv("REEL_SUB_SIZE", "56"))
        sub_margin_v = int(os.getenv("REEL_SUB_MARGIN_V", "120"))
        sub_margin_h = int(os.getenv("REEL_SUB_MARGIN_H", "70"))
        sub_outline = int(os.getenv("REEL_SUB_OUTLINE", "3"))
        sub_shadow = int(os.getenv("REEL_SUB_SHADOW", "1"))
        sub_font = sub_font.replace("'", "")

        srt_escaped = srt_path.replace("\\", "/").replace(":", "\\:")
        vf += (
            f",subtitles='{srt_escaped}'"
            f":force_style='FontName={sub_font},FontSize={sub_size},"
            f"PrimaryColour=&H00FFFFFF,OutlineColour=&H00202020,"
            f"BackColour=&H90000000,Bold=1,Alignment=2,WrapStyle=2,"
            f"BorderStyle=3,MarginL={sub_margin_h},MarginR={sub_margin_h},"
            f"MarginV={sub_margin_v},Outline={sub_outline},Shadow={sub_shadow}'"
        )

    # ── Build command ─────────────────────────────────────────
    ffmpeg_bin = _resolve_ffmpeg_executable()
    if not ffmpeg_bin:
        msg = (
            "FFmpeg executable not found. Install FFmpeg or add imageio-ffmpeg to the environment."
        )
        console.print(f"[red]✗ {msg}[/red]")
        return {
            **state,
            "errors": [f"ffmpeg: {msg}"],
            "current_step": "ffmpeg_failed",
        }

    cmd = [ffmpeg_bin, "-y"]

    # Inputs
    cmd += ["-stream_loop", "-1", "-i", bg_video]   # loop background
    if voice_audio and Path(voice_audio).exists():
        cmd += ["-i", voice_audio]
    if music_path and Path(music_path).exists():
        cmd += ["-i", music_path]

    # Video filter
    cmd += ["-vf", vf]

    # Audio mixing
    has_voice = voice_audio and Path(voice_audio).exists()
    has_music = music_path and Path(music_path).exists()

    if has_voice and has_music:
        cmd += [
            "-filter_complex",
            "[1:a]volume=1.0[voice];[2:a]volume=0.15[music];[voice][music]amix=inputs=2:duration=first[aout]",
            "-map", "0:v", "-map", "[aout]",
        ]
    elif has_voice:
        cmd += ["-map", "0:v", "-map", "1:a"]
    else:
        cmd += ["-an"]

    # Output settings
    cmd += [
        "-t", str(duration),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-c:a", "aac",
        "-b:a", "128k",
        "-r", str(fps),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        output_path,
    ]

    console.print(f"[dim]Motion style: {motion_style}[/dim]")
    console.print(f"[dim]Running: {' '.join(cmd[:8])}...[/dim]")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except FileNotFoundError:
        msg = "FFmpeg executable is not available on this machine"
        console.print(f"[red]✗ {msg}[/red]")
        return {
            **state,
            "errors": [f"ffmpeg: {msg}"],
            "current_step": "ffmpeg_failed",
        }

    if result.returncode != 0:
        error_msg = result.stderr[-500:] if result.stderr else "Unknown FFmpeg error"
        console.print(f"[red]✗ FFmpeg error: {error_msg}[/red]")
        return {
            **state,
            "errors": [f"ffmpeg: {error_msg}"],
            "current_step": "ffmpeg_failed",
        }

    console.print(f"[green]✓ Reel exported → {output_path}[/green]")

    return {
        **state,
        "motion_style": motion_style,
        "output_path": output_path,
        "current_step": "ffmpeg_done",
    }


# ─────────────────────────────────────────────────────────────
# 7. THUMBNAIL NODE
# ─────────────────────────────────────────────────────────────

def thumbnail_node(state: ReelState) -> ReelState:
    """Extract a thumbnail from the reel at the 2-second mark."""
    console.print("[bold cyan]🖼️  Extracting thumbnail...[/bold cyan]")

    output_path = state.get("output_path", "")
    if not output_path or not Path(output_path).exists():
        return {**state, "current_step": "done", "completed": True}

    thumb_path = output_path.replace(".mp4", "_thumb.jpg")

    ffmpeg_bin = _resolve_ffmpeg_executable()
    if not ffmpeg_bin:
        return {**state, "current_step": "done", "completed": True}

    cmd = [
        ffmpeg_bin, "-y",
        "-ss", "2",
        "-i", output_path,
        "-vframes", "1",
        "-q:v", "2",
        thumb_path,
    ]
    subprocess.run(cmd, capture_output=True)

    console.print(f"[green]✓ Thumbnail → {thumb_path}[/green]")

    return {
        **state,
        "thumbnail_path": thumb_path,
        "current_step": "done",
        "completed": True,
    }
