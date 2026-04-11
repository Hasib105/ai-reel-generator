"""
nodes.py — All LangGraph Node Functions

Each function is a node in the graph:
  1. research_node       → Tavily search for topic context
  2. script_node         → Gemini generates hook/script/captions
    3. tts_node            → Gemini TTS converts script to voice
  4. video_search_node   → Local FFmpeg motion background generation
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
import time
from pathlib import Path

import requests
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from rich.console import Console

from config import settings
from motion_graphics import (
    create_motion_background_video,
)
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

from models import ScriptOutput

def script_node(state: ReelState) -> ReelState:
    """Use Gemini to generate hook, script, structured segments with timing + animations."""
    console.print("[bold cyan]✍️  Generating script with Gemini...[/bold cyan]")

    client = genai.Client(api_key=settings.google_api_key or os.getenv("GOOGLE_API_KEY"))

    style_instructions = {
        "educational": "Teach clearly, use simple language, add surprising facts.",
        "viral":       "Make it shocking, emotional, create FOMO, be bold.",
        "storytelling": "Tell a mini story with tension and resolution.",
        "cinematic":    "Make it feel like a movie trailer. Dramatic pauses, evocative words.",
        "news":         "Report it like a breaking news segment. Fast-paced, factual, urgent.",
        "comedy":       "Make it funny, lighthearted, and engaging. Use humor and wit.",
        "motivational": "Inspire the viewer. Use strong, empowering, and uplifting language.",
        "auto":         "Analyze the topic and choose the absolute best style (e.g. viral, educational).",
    }
    style_hint = style_instructions.get(state.get("style", "auto"), style_instructions["auto"])
    duration = state.get('duration', 30)

    prompt = f"""
You are an expert short-form video scriptwriter AND motion-graphics director for Instagram Reels and TikTok.

RESEARCH CONTEXT:
{state.get("research_summary", f"Topic: {state['topic']}")}

TASK: Create a {duration}-second reel with PRECISE scene-by-scene timing.
Style: {state.get('style', 'viral')} — {style_hint}
Language: {state.get('language', 'English')}

CRITICAL RULES FOR SEGMENTS:
1. The FIRST segment is always the hook (duration ~3 seconds, animation "zoom_in" or "pop")
2. The LAST segment should be the CTA (animation "fade_in")
3. Each segment = ONE sentence or ONE idea shown on screen
4. Duration per segment: between 2.0 and 4.0 seconds
5. Total of all (duration + delay_before) MUST equal approximately {duration} seconds
6. If the topic involves a LIST (e.g. "5 tools", "3 tips", "7 reasons"):
   - EACH ITEM must be its OWN separate segment — NO cramming multiple items into one segment
   - Example for "5 AI tools": 5 separate segments, one per tool
   - Each item segment text should be just the item name/phrase (max 6 words)
7. delay_before adds a visual gap/breathing room between segments (0.0 to 0.5 seconds)
8. text = what appears on screen. Keep sentences structurally whole, DO NOT combine words together.
   Ensure words are appropriately separated by spaces.
9. voiceover = what narrator says (can be longer, natural speech)

ANIMATION OPTIONS (choose per segment to create variety):
- "fade_in": Text smoothly fades in and fades out — use for calm, professional reveals
- "slide_up": Text slides up from below with bounce — use for list items, energetic reveals
- "slide_down": Text slides down from above smoothly — use for dramatic statements
- "zoom_in": Text zooms in with smooth entrance — use for hooks, shocking reveals
- "pop": Text pops in with elastic bounce — use for fun, playful, exciting content
- "scale_bounce": Text bounces with elastic effect — use for emphasis, numbers, stats
- "shake": Text enters with attention-grabbing shake — use for warnings, important facts
- "wave": Text gently waves — use for calm, flowing content
- "typewriter": Text snaps in quickly — use for quotes, technical content

VARIETY RULE: Do NOT use the same animation for all segments. Mix at least 3-4 different animation types across the reel to keep it visually dynamic and engaging.

Additional rules:
- Hook must create instant curiosity or shock
- Script (voiceover combined) must be conversational, not robotic
- Choose motion_style that best matches topic energy:
    - cinematic_drift: premium, emotional, calm authority
    - punch_zoom: intense, dramatic, high tension reveals
    - smooth_parallax: clean educational explainers
    - energetic_sway: fast, youthful, trend-heavy viral content
    - static_lock: only when topic is very serious/minimal
- Choose background_style for the LOCAL generated background based on the topic:
    - neural_grid: AI, machine learning, futuristic explainers
    - floating_cards: product comparisons, step-by-step explainers, listicles
    - code_stream: engineering, coding, developer topics
    - news_wall: current events, updates, headline-driven topics
    - cinematic_glow: premium storytelling, emotional, dramatic concepts
    - playful_shapes: simple educational, creator tips, approachable content
    - minimal_mesh: serious, clean, minimal explainers
"""

    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ScriptOutput,
        ),
    )
    raw = (response.text or "").strip()

    # Parse JSON directly
    try:
        if hasattr(response, "parsed") and response.parsed:
            data = response.parsed.model_dump()
        else:
            data = json.loads(raw)
    except Exception:
        console.print("[yellow]⚠ Failed to parse JSON, falling back...[/yellow]")
        data = {"hook": "", "script": "", "segments": []}

    # Extract segments and validate/fix them
    segments = data.get("segments", [])
    segments = _validate_segments(segments, duration)

    # Build legacy subtitles from segments for SRT compatibility
    subtitles = _segments_to_subtitles(segments)

    chosen_style = data.get("suggested_style", state.get("style", "viral"))

    console.print(f"[green]✓ Hook: {data.get('hook', '')[:60]}...[/green]")
    console.print(f"[green]✓ Style chosen: {chosen_style}[/green]")
    console.print(f"[green]✓ Background style: {data.get('background_style', 'auto')}[/green]")
    console.print(f"[green]✓ Generated {len(segments)} scene segments[/green]")

    for i, seg in enumerate(segments):
        anim = seg.get('animation', 'fade_in')
        dur = seg.get('duration', 3.0)
        text = seg.get('text', '')[:40]
        console.print(f"  [dim]  Seg {i+1}: [{anim}] {dur}s — \"{text}\"[/dim]")

    return {
        **state,
        "style": chosen_style,
        "hook": data.get("hook", ""),
        "script": data.get("script", ""),
        "segments": segments,
        "subtitles": subtitles,
        "caption": data.get("caption", ""),
        "hashtags": data.get("hashtags", []),
        "cta": data.get("cta", "Follow for more!"),
        "video_query": data.get("video_query", state["topic"]),
        "motion_style": data.get("motion_style", ""),
        "background_style": data.get("background_style", ""),
        "current_step": "script_done",
    }


def _validate_segments(segments: list, target_duration: int) -> list:
    """Validate and fix AI-generated segments to ensure proper timing."""
    if not segments:
        return []

    valid_animations = {
        "fade_in", "fade_out", "slide_up", "slide_down",
        "zoom_in", "pop", "typewriter", "scale_bounce",
        "shake", "wave",
    }

    cleaned = []
    for seg in segments:
        s = {
            "text": str(seg.get("text", "")).strip(),
            "voiceover": str(seg.get("voiceover", "")).strip(),
            "duration": float(seg.get("duration", 3.0)),
            "animation": str(seg.get("animation", "fade_in")).strip().lower(),
            "delay_before": float(seg.get("delay_before", 0.0)),
        }
        # Clamp duration
        s["duration"] = max(1.5, min(6.0, s["duration"]))
        # Clamp delay
        s["delay_before"] = max(0.0, min(1.0, s["delay_before"]))
        # Fallback animation
        if s["animation"] not in valid_animations:
            s["animation"] = "fade_in"
        if s["text"]:
            cleaned.append(s)

    if not cleaned:
        return []

    # Scale timing to fit target_duration
    total_time = sum(s["duration"] + s["delay_before"] for s in cleaned)
    if total_time > 0 and abs(total_time - target_duration) > 2.0:
        scale = target_duration / total_time
        for s in cleaned:
            s["duration"] = round(s["duration"] * scale, 2)
            s["delay_before"] = round(s["delay_before"] * scale, 2)
            s["duration"] = max(1.5, s["duration"])

    return cleaned


def _segments_to_subtitles(segments: list) -> list:
    """Convert structured segments to legacy subtitle format for SRT generation."""
    subtitles = []
    current_time = 0.0
    for seg in segments:
        start = current_time + seg.get("delay_before", 0.0)
        end = start + seg.get("duration", 3.0)
        subtitles.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "text": seg.get("text", ""),
        })
        current_time = end
    return subtitles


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
        "cinematic": "cinematic_drift",
        "news": "punch_zoom",
        "comedy": "energetic_sway",
        "motivational": "smooth_parallax",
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
        f"y='(in_h-out_h)/2+{pan_y}*sin(t*{s1:.2f})',"
        f"gblur=sigma=5"
    )


def _fit_caption_text(text: str, max_chars: int = 26, max_lines: int = 2) -> str:
    """Wrap subtitle/hook text so it fits a vertical frame without overflowing."""
    clean = _repair_subtitle_spacing(text)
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


def _repair_subtitle_spacing(text: str) -> str:
    """Repair common glued-word subtitle artifacts before wrapping text."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return ""

    return clean


# ─────────────────────────────────────────────────────────────
# 3. TTS NODE  (Gemini TTS)
# ─────────────────────────────────────────────────────────────

def tts_node(state: ReelState) -> ReelState:
    """Convert the script to voice audio (WAV) using Gemini TTS and sync segments."""
    console.print("[bold cyan]🎙️  Converting script to voice (and syncing subtitles)...[/bold cyan]")

    if not state.get("audio_enabled", True):
        console.print("[yellow]⚠ Audio disabled — skipping TTS and rendering a silent reel[/yellow]")
        return {
            **state,
            "voice_audio_path": None,
            "current_step": "tts_skipped",
        }

    output_dir = Path(os.getenv("OUTPUT_DIR", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    voice_path = str(output_dir / "voice.wav")

    client = genai.Client(api_key=settings.google_api_key or os.getenv("GOOGLE_API_KEY"))

    segments = state.get("segments", [])
    if not segments:
        # Fallback if no segments are found
        full_script = f"{state['hook']}. {state['script']} {state['cta']}"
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
            return {**state, "errors": [f"tts: {str(e)}"], "current_step": "tts_failed"}

        audio_bytes = _extract_wav_from_response(response)
        with open(voice_path, "wb") as f:
            f.write(audio_bytes)

        console.print(f"[green]✓ Voice saved → {voice_path}[/green]")
        return {**state, "voice_audio_path": voice_path, "current_step": "tts_done"}

    # Process segment by segment to perfectly sync audio duration with visual duration
    out_frames = bytearray()
    sample_rate = settings.gemini_tts_sample_rate
    channels = 1
    sampwidth = 2
    
    console.print(f"  [dim]Generating audio for {len(segments)} segments to ensure precision sync...[/dim]")

    updated_segments = []
    
    for i, seg in enumerate(segments):
        # Prefer the voiceover field, fallback to on-screen text
        text_to_speak = seg.get("voiceover", "").strip() or seg.get("text", "").strip()
        if not text_to_speak:
            updated_segments.append(seg)
            continue
            
        try:
            time.sleep(2)
            for retry in range(3):
                try:
                    response = client.models.generate_content(
                        model=settings.gemini_tts_model,
                        contents=text_to_speak,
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
                    break
                except genai_errors.APIError as e:
                    if "429" in str(e) and retry < 2:
                        console.print(f"  [dim]Rate limit hit. Waiting 60s before retry...[/dim]")
                        time.sleep(60)
                    else:
                        raise e
            wav_bytes = _extract_wav_from_response(response)
            
            with wave.open(io.BytesIO(wav_bytes), "rb") as w:
                frames = w.readframes(w.getnframes())
                sr = w.getframerate()
                sw = w.getsampwidth()
                ch = w.getnchannels()
                
                sample_rate = sr
                sampwidth = sw
                channels = ch
                
                audio_duration = len(frames) / (sr * sw * ch)
                
                delay = float(seg.get("delay_before", 0.0))
                if delay > 0.0:
                    silence_frames = int(delay * sr)
                    silence_bytes_len = silence_frames * sw * ch
                    out_frames.extend(b'\x00' * silence_bytes_len)
                
                # UPDATE DURATION TO EXACT AUDIO LENGTH FOR SYNC
                seg["duration"] = round(audio_duration, 3)
                
                out_frames.extend(frames)
                updated_segments.append(seg)
                
        except Exception as e:
            console.print(f"[yellow]⚠ Failed to generate TTS for segment {i+1}: {e}[/yellow]")
            updated_segments.append(seg)
            continue
            
    with wave.open(voice_path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(sample_rate)
        w.writeframes(out_frames)

    total_actual_duration = sum((float(seg.get("delay_before", 0.0)) + float(seg.get("duration", 0.0))) for seg in updated_segments)
    # Add a small buffer to the total duration to prevent cutoff
    state_duration = int(total_actual_duration + 1.0) 

    # Re-build subtitles based on correctly sync'd audio times
    subtitles = _segments_to_subtitles(updated_segments)

    console.print(f"[green]✓ Voice saved & segments synced → {voice_path} ({total_actual_duration:.2f}s)[/green]")

    return {
        **state,
        "segments": updated_segments,
        "subtitles": subtitles,
        "duration": state_duration,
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
# 4. BACKGROUND NODE  (Local Motion Graphics)
# ─────────────────────────────────────────────────────────────

def video_search_node(state: ReelState) -> ReelState:
    """Generate a local abstract motion background for educational reels."""
    console.print("[bold cyan]🎬 Generating local motion-graphics background...[/bold cyan]")

    output_dir = Path(os.getenv("OUTPUT_DIR", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = str(output_dir / "background.mp4")
    ffmpeg_bin = _resolve_ffmpeg_executable()

    try:
        if not ffmpeg_bin:
            raise RuntimeError("FFmpeg executable not found")
        create_motion_background_video(
            path=video_path,
            duration=float(state.get("duration", 30) or 30),
            ffmpeg_bin=ffmpeg_bin,
            motion_style=_pick_motion_style(state),
            background_style=str(state.get("background_style", "") or ""),
        )
        console.print(f"[green]✓ Motion background saved → {video_path}[/green]")
    except Exception as e:
        console.print(f"[yellow]⚠ Motion background generation failed ({e}) — using placeholder[/yellow]")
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
    """Generate an SRT subtitle file from the segment/subtitle data."""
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
    Merge background video + voiceover + animated text segments + optional music
    into a final vertical reel (1080x1920, 9:16).

    Instead of static SRT subtitles, each AI-generated segment is rendered as
    an individually animated drawtext overlay with fade/slide/zoom/pop effects.
    """
    console.print("[bold cyan]🎬 Compositing reel with FFmpeg...[/bold cyan]")

    output_dir = Path(os.getenv("OUTPUT_DIR", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    topic_slug = re.sub(r"[^a-z0-9]+", "_", state["topic"].lower())[:30]
    output_path = str(output_dir / f"reel_{topic_slug}.mp4")

    bg_video    = state.get("background_video_path", "")
    voice_audio = state.get("voice_audio_path", "")
    music_path  = state.get("music_path", "")
    duration    = state.get("duration", 30)
    segments    = state.get("segments", [])

    width  = int(os.getenv("REEL_WIDTH", 1080))
    height = int(os.getenv("REEL_HEIGHT", 1920))
    fps    = int(os.getenv("REEL_FPS", 30))
    ffmpeg_bin = _resolve_ffmpeg_executable()
    motion_style = _pick_motion_style(state)

    # ── Build FFmpeg filter graph ─────────────────────────────
    seed_text = f"{state.get('topic', '')}|{state.get('style', '')}|{motion_style}"
    motion_seed = int(hashlib.md5(seed_text.encode("utf-8")).hexdigest()[:8], 16)

    vf = _build_background_motion_filter(width, height, motion_style, motion_seed)

    # ── Add per-segment animated text overlays ────────────────
    segment_filters = _build_segment_drawtext_filters(segments, state)
    if segment_filters:
        vf += segment_filters
        console.print(f"[green]✓ Added {len(segments)} animated text segments[/green]")
    else:
        # Fallback: use SRT subtitles if no segments are available
        srt_path = state.get("srt_path", "")
        if srt_path and Path(srt_path).exists():
            sub_font = os.getenv("REEL_SUB_FONT", "Montserrat").replace("'", "")
            sub_size = int(os.getenv("REEL_SUB_SIZE", "56"))
            sub_margin_v = int(os.getenv("REEL_SUB_MARGIN_V", "120"))
            sub_margin_h = int(os.getenv("REEL_SUB_MARGIN_H", "70"))
            sub_outline = int(os.getenv("REEL_SUB_OUTLINE", "3"))
            sub_shadow = int(os.getenv("REEL_SUB_SHADOW", "1"))

            srt_escaped = srt_path.replace("\\", "/").replace(":", "\\\\:")
            vf += (
                f",subtitles='{srt_escaped}'"
                f":force_style='FontName={sub_font},FontSize={sub_size},"
                f"PrimaryColour=&H00FFFFFF,OutlineColour=&H00202020,"
                f"BackColour=&H90000000,Bold=1,Alignment=2,WrapStyle=2,"
                f"BorderStyle=3,MarginL={sub_margin_h},MarginR={sub_margin_h},"
                f"MarginV={sub_margin_v},Outline={sub_outline},Shadow={sub_shadow}'"
            )

    # ── Build command ─────────────────────────────────────────
    if not ffmpeg_bin:
        msg = (
            "FFmpeg executable not found. Install FFmpeg or add imageio-ffmpeg to the environment."
        )
        console.print(f"[red]✗ {msg}[/red]")
        return {
            **state,
            "errors": state.get("errors", []) + [f"ffmpeg: {msg}"],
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
            "errors": state.get("errors", []) + [f"ffmpeg: {msg}"],
            "current_step": "ffmpeg_failed",
        }

    if result.returncode != 0:
        error_msg = result.stderr[-500:] if result.stderr else "Unknown FFmpeg error"
        console.print(f"[red]✗ FFmpeg error: {error_msg}[/red]")
        return {
            **state,
            "errors": state.get("errors", []) + [f"ffmpeg: {error_msg}"],
            "current_step": "ffmpeg_failed",
        }

    console.print(f"[green]✓ Reel exported → {output_path}[/green]")

    return {
        **state,
        "motion_style": motion_style,
        "render_pipeline": "ffmpeg",
        "output_path": output_path,
        "current_step": "ffmpeg_done",
    }


# ─────────────────────────────────────────────────────────────
# TEXT STYLING CONFIGURATION
# ─────────────────────────────────────────────────────────────

class TextStyle:
    """Configuration for different text styles used in reels."""

    # Font families (system fonts that work cross-platform)
    FONT_HOOK = os.getenv("REEL_FONT_HOOK", "Impact")
    FONT_EMPHASIS = os.getenv("REEL_FONT_EMPHASIS", "Arial Black")
    FONT_BODY = os.getenv("REEL_FONT_BODY", "Arial")
    FONT_CTA = os.getenv("REEL_FONT_CTA", "Arial Black")

    # Font sizes
    SIZE_HOOK = int(os.getenv("REEL_SIZE_HOOK", "78"))
    SIZE_EMPHASIS = int(os.getenv("REEL_SIZE_EMPHASIS", "64"))
    SIZE_BODY = int(os.getenv("REEL_SIZE_BODY", "54"))
    SIZE_CTA = int(os.getenv("REEL_SIZE_CTA", "58"))

    # Colors (FFmpeg format: white, yellow, #RRGGBB, etc.)
    COLOR_PRIMARY = os.getenv("REEL_COLOR_PRIMARY", "white")
    COLOR_HIGHLIGHT = os.getenv("REEL_COLOR_HIGHLIGHT", "#FFD700")  # Gold
    COLOR_ACCENT = os.getenv("REEL_COLOR_ACCENT", "#00D4FF")  # Cyan
    COLOR_CTA = os.getenv("REEL_COLOR_CTA", "#FF6B6B")  # Coral red

    # Background box settings
    BOX_ENABLED = os.getenv("REEL_BOX_ENABLED", "true").lower() == "true"
    BOX_COLOR = os.getenv("REEL_BOX_COLOR", "black@0.7")
    BOX_BORDER_W = int(os.getenv("REEL_BOX_BORDER", "20"))

    # Shadow/glow settings
    SHADOW_ENABLED = os.getenv("REEL_SHADOW_ENABLED", "true").lower() == "true"
    SHADOW_COLOR = os.getenv("REEL_SHADOW_COLOR", "black@0.8")
    SHADOW_X = int(os.getenv("REEL_SHADOW_X", "3"))
    SHADOW_Y = int(os.getenv("REEL_SHADOW_Y", "3"))

    # Border/outline
    BORDER_WIDTH = int(os.getenv("REEL_BORDER_WIDTH", "5"))
    BORDER_COLOR = os.getenv("REEL_BORDER_COLOR", "black@0.9")

    # Text positioning (percentage of screen height)
    POS_HOOK_Y = float(os.getenv("REEL_POS_HOOK_Y", "0.38"))
    POS_BODY_Y = float(os.getenv("REEL_POS_BODY_Y", "0.70"))
    POS_CTA_Y = float(os.getenv("REEL_POS_CTA_Y", "0.82"))

    # Animation timing
    ANIM_FADE_IN = float(os.getenv("REEL_ANIM_FADE_IN", "0.25"))
    ANIM_FADE_OUT = float(os.getenv("REEL_ANIM_FADE_OUT", "0.35"))

    # Max characters per line
    MAX_CHARS = int(os.getenv("REEL_MAX_CHARS", "22"))
    MAX_LINES = int(os.getenv("REEL_MAX_LINES", "2"))


def _escape_drawtext(text: str) -> str:
    """Escape text for FFmpeg drawtext filter."""
    return (
        text
        .replace("\\", r"\\")
        .replace(":", r"\:")
        .replace("'", r"\'")
        .replace("%", r"\%")
    )


def _get_segment_type(index: int, total: int, text: str) -> str:
    """Determine segment type based on position and content."""
    text_lower = text.lower()

    # First segment is always hook
    if index == 0:
        return "hook"

    # Last segment is usually CTA
    if index == total - 1:
        cta_keywords = ["follow", "subscribe", "comment", "like", "share", "click", "tap", "swipe"]
        if any(kw in text_lower for kw in cta_keywords):
            return "cta"

    # Check for emphasis keywords (numbers, questions, exclamations)
    if any(c.isdigit() for c in text) or "?" in text or "!" in text:
        return "emphasis"

    # Check for list items (numbered or bulleted content)
    if text[0].isdigit() or text.startswith(("•", "-", "→", "►")):
        return "list_item"

    return "body"


def _get_style_for_segment(seg_type: str) -> dict:
    """Get font, size, color configuration for a segment type."""
    styles = {
        "hook": {
            "font": TextStyle.FONT_HOOK,
            "size": TextStyle.SIZE_HOOK,
            "color": TextStyle.COLOR_PRIMARY,
            "y_pos": TextStyle.POS_HOOK_Y,
            "box": True,
            "shadow_layers": 2,
        },
        "emphasis": {
            "font": TextStyle.FONT_EMPHASIS,
            "size": TextStyle.SIZE_EMPHASIS,
            "color": TextStyle.COLOR_HIGHLIGHT,
            "y_pos": TextStyle.POS_BODY_Y,
            "box": True,
            "shadow_layers": 1,
        },
        "list_item": {
            "font": TextStyle.FONT_BODY,
            "size": TextStyle.SIZE_BODY,
            "color": TextStyle.COLOR_ACCENT,
            "y_pos": TextStyle.POS_BODY_Y,
            "box": True,
            "shadow_layers": 1,
        },
        "cta": {
            "font": TextStyle.FONT_CTA,
            "size": TextStyle.SIZE_CTA,
            "color": TextStyle.COLOR_CTA,
            "y_pos": TextStyle.POS_CTA_Y,
            "box": True,
            "shadow_layers": 1,
        },
        "body": {
            "font": TextStyle.FONT_BODY,
            "size": TextStyle.SIZE_BODY,
            "color": TextStyle.COLOR_PRIMARY,
            "y_pos": TextStyle.POS_BODY_Y,
            "box": TextStyle.BOX_ENABLED,
            "shadow_layers": 1,
        },
    }
    return styles.get(seg_type, styles["body"])


def _build_eased_alpha(start: float, end: float, fade_in: float, fade_out: float) -> str:
    """
    Build smooth eased alpha expression using sine easing.
    Creates professional-looking fade in/out with smooth acceleration.
    """
    # Sine easing: sin(x * PI/2) for smooth acceleration
    # FFmpeg doesn't have PI, so we use 1.5708 ≈ PI/2
    hold_start = start + fade_in
    hold_end = end - fade_out

    return (
        f"'if(lt(t,{start:.3f}),0,"
        f"if(lt(t,{hold_start:.3f}),"
        f"sin((t-{start:.3f})/{fade_in:.3f}*1.5708),"
        f"if(lt(t,{hold_end:.3f}),1,"
        f"if(lt(t,{end:.3f}),"
        f"sin(1.5708+({end:.3f}-t)/{fade_out:.3f}*1.5708)*0.5+0.5,"
        f"0))))'"
    )


def _build_segment_drawtext_filters(segments: list, state: dict) -> str:
    """
    Build professional animated text overlays using FFmpeg drawtext.

    Features:
    - Multiple font styles based on content type (hook, body, CTA, emphasis)
    - Text background boxes for readability
    - Smooth eased animations (sine easing)
    - Shadow/glow effects for depth
    - Consistent center alignment
    - Word highlighting for emphasis words
    """
    if not segments:
        return ""

    filter_chain = ""
    current_time = 0.0
    total_segments = len(segments)

    for i, seg in enumerate(segments):
        delay = seg.get("delay_before", 0.0)
        dur = seg.get("duration", 3.0)
        anim = seg.get("animation", "fade_in")
        raw_text = seg.get("text", "").strip()

        if not raw_text:
            current_time += delay + dur
            continue

        seg_start = current_time + delay
        seg_end = seg_start + dur
        current_time = seg_end

        # Determine segment type and get style
        seg_type = _get_segment_type(i, total_segments, raw_text)
        style = _get_style_for_segment(seg_type)

        # Fit text to screen width
        fitted = _fit_caption_text(
            raw_text,
            max_chars=TextStyle.MAX_CHARS,
            max_lines=TextStyle.MAX_LINES
        )
        escaped = _escape_drawtext(fitted)

        # Animation timing
        fade_in = min(TextStyle.ANIM_FADE_IN, dur * 0.12)
        fade_out = min(TextStyle.ANIM_FADE_OUT, dur * 0.18)

        # Build the layered text effect
        text_filters = _build_layered_text(
            text=escaped,
            style=style,
            animation=anim,
            start=seg_start,
            end=seg_end,
            fade_in=fade_in,
            fade_out=fade_out,
            seg_type=seg_type,
        )

        filter_chain += text_filters

    return filter_chain


def _build_layered_text(
    text: str,
    style: dict,
    animation: str,
    start: float,
    end: float,
    fade_in: float,
    fade_out: float,
    seg_type: str,
) -> str:
    """
    Build multi-layered text effect with shadow, glow, and main text.
    This creates depth and makes text pop against any background.
    """
    layers = ""

    font = style["font"].replace("'", "")
    size = style["size"]
    color = style["color"]
    y_pos = style["y_pos"]

    # Get animation expressions
    alpha_expr, x_expr, y_expr = _get_pro_animation_expressions(
        animation, start, end, fade_in, fade_out, y_pos
    )

    # Layer 1: Background box (if enabled)
    if style.get("box") and TextStyle.BOX_ENABLED:
        layers += (
            f",drawtext=text='{text}'"
            f":font='{font}'"
            f":fontsize={size}"
            f":fontcolor={TextStyle.BOX_COLOR}"
            f":box=1"
            f":boxcolor={TextStyle.BOX_COLOR}"
            f":boxborderw={TextStyle.BOX_BORDER_W}"
            f":x={x_expr}"
            f":y={y_expr}"
            f":alpha={alpha_expr}"
            f":enable='between(t,{start:.3f},{end:.3f})'"
        )

    # Layer 2: Shadow layers for depth
    if TextStyle.SHADOW_ENABLED:
        shadow_count = style.get("shadow_layers", 1)
        for s in range(shadow_count, 0, -1):
            shadow_offset = TextStyle.SHADOW_X * s
            shadow_y_offset = TextStyle.SHADOW_Y * s
            shadow_alpha = 0.4 / s

            # Shadow position offset
            shadow_x = f"({x_expr[1:-1]})+{shadow_offset}"
            shadow_y = f"({y_expr[1:-1]})+{shadow_y_offset}"

            layers += (
                f",drawtext=text='{text}'"
                f":font='{font}'"
                f":fontsize={size}"
                f":fontcolor={TextStyle.SHADOW_COLOR}"
                f":x='{shadow_x}'"
                f":y='{shadow_y}'"
                f":alpha='({alpha_expr[1:-1]})*{shadow_alpha}'"
                f":enable='between(t,{start:.3f},{end:.3f})'"
            )

    # Layer 3: Text outline/border for contrast
    layers += (
        f",drawtext=text='{text}'"
        f":font='{font}'"
        f":fontsize={size}"
        f":fontcolor={color}"
        f":borderw={TextStyle.BORDER_WIDTH}"
        f":bordercolor={TextStyle.BORDER_COLOR}"
        f":x={x_expr}"
        f":y={y_expr}"
        f":alpha={alpha_expr}"
        f":enable='between(t,{start:.3f},{end:.3f})'"
    )

    # Layer 4: Main text (clean, on top)
    layers += (
        f",drawtext=text='{text}'"
        f":font='{font}'"
        f":fontsize={size}"
        f":fontcolor={color}"
        f":x={x_expr}"
        f":y={y_expr}"
        f":alpha={alpha_expr}"
        f":enable='between(t,{start:.3f},{end:.3f})'"
    )

    return layers


def _get_pro_animation_expressions(
    animation: str,
    start: float,
    end: float,
    fade_in: float,
    fade_out: float,
    y_pos: float,
) -> tuple:
    """
    Return professional (alpha_expr, x_expr, y_expr) with smooth easing.

    Animation types:
    - fade_in: Smooth fade with sine easing
    - slide_up: Slide from below with bounce easing
    - slide_down: Slide from above
    - zoom_in: Scale-like effect with position
    - pop: Bouncy entrance
    - typewriter: Quick reveal
    - scale_bounce: Elastic bounce effect
    """
    dur = end - start
    y_center = f"h*{y_pos}"

    # Smooth eased alpha (used by most animations)
    alpha_eased = _build_eased_alpha(start, end, fade_in, fade_out)

    if animation == "fade_in":
        return (
            alpha_eased,
            "'(w-text_w)/2'",
            f"'{y_center}'",
        )

    elif animation == "slide_up":
        # Slide up with overshoot then settle (bounce easing)
        slide_dist = 100
        settle_time = min(0.5, dur * 0.25)
        return (
            alpha_eased,
            "'(w-text_w)/2'",
            (
                f"'{y_center}+{slide_dist}"
                f"*(1-min(1,(t-{start:.3f})/{settle_time:.3f}))"
                f"*(1+0.15*sin((t-{start:.3f})*12)*exp(-4*(t-{start:.3f})))'"
            ),
        )

    elif animation == "slide_down":
        slide_dist = 80
        settle_time = min(0.4, dur * 0.2)
        return (
            alpha_eased,
            "'(w-text_w)/2'",
            (
                f"'{y_center}-{slide_dist}"
                f"*(1-min(1,(t-{start:.3f})/{settle_time:.3f}))'"
            ),
        )

    elif animation == "zoom_in":
        # Simulate zoom by moving from slightly above and scaling feel
        return (
            alpha_eased,
            "'(w-text_w)/2'",
            (
                f"'{y_center}-25*exp(-6*(t-{start:.3f}))'"
            ),
        )

    elif animation == "pop":
        # Bouncy pop entrance with elastic overshoot
        return (
            alpha_eased,
            "'(w-text_w)/2'",
            (
                f"'{y_center}-50"
                f"*exp(-8*(t-{start:.3f}))"
                f"*cos(18*(t-{start:.3f}))'"
            ),
        )

    elif animation == "scale_bounce":
        # Elastic bounce (simulated via Y movement)
        return (
            alpha_eased,
            "'(w-text_w)/2'",
            (
                f"'{y_center}+30*sin(15*(t-{start:.3f}))*exp(-5*(t-{start:.3f}))'"
            ),
        )

    elif animation == "typewriter":
        # Quick snap-in appearance
        snap_time = min(0.1, dur * 0.05)
        alpha_snap = (
            f"'if(lt(t,{start + snap_time:.3f}),"
            f"(t-{start:.3f})/{snap_time:.3f},"
            f"if(lt(t,{end - fade_out:.3f}),1,"
            f"({end:.3f}-t)/{fade_out:.3f}))'"
        )
        return (
            alpha_snap,
            "'(w-text_w)/2'",
            f"'{y_center}'",
        )

    elif animation == "shake":
        # Entrance with small shake
        return (
            alpha_eased,
            (
                f"'(w-text_w)/2+8*sin(25*(t-{start:.3f}))*exp(-6*(t-{start:.3f}))'"
            ),
            f"'{y_center}'",
        )

    elif animation == "wave":
        # Gentle wave motion
        return (
            alpha_eased,
            "'(w-text_w)/2'",
            (
                f"'{y_center}+10*sin(4*(t-{start:.3f}))'"
            ),
        )

    else:
        # Default: simple fade
        return (
            alpha_eased,
            "'(w-text_w)/2'",
            f"'{y_center}'",
        )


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
