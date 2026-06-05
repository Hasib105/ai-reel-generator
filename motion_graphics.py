"""
motion_graphics.py — Local MoviePy + FFmpeg educational reel renderer

This render path avoids external stock-footage APIs and instead creates a
clean motion-graphics reel:

1. FFmpeg generates a soft animated abstract background locally
2. FFmpeg renders a transparent animated topic-title overlay
3. MoviePy assembles background, title overlay, and audio into a draft
4. FFmpeg encodes the final reel
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class MotionGraphicsResult:
    output_path: str
    draft_path: str
    overlay_path: str
    render_pipeline: str
    warnings: list[str]


def render_hybrid_reel(
    state: dict[str, Any],
    output_dir: Path,
    ffmpeg_bin: str | None,
) -> MotionGraphicsResult | None:
    """
    Attempt the local motion-graphics render path.

    Returns None if the configured renderer should fall back to the legacy
    FFmpeg-only path.
    """
    requested_renderer = str(state.get("renderer", "auto")).lower().strip()
    if requested_renderer == "ffmpeg":
        return None

    if importlib.util.find_spec("moviepy") is None:
        if requested_renderer == "hybrid":
            raise RuntimeError("Hybrid renderer requested but moviepy is not installed")
        return None

    if not ffmpeg_bin:
        if requested_renderer == "hybrid":
            raise RuntimeError("Hybrid renderer requested but FFmpeg is not available")
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    duration = float(state.get("duration", 30) or 30)

    background_path = str(state.get("background_video_path", "") or "")
    if not background_path or not Path(background_path).exists():
        background_path = str(output_dir / f"{slugify(str(state.get('topic', 'reel')))}_motion_bg.mp4")
        create_motion_background_video(
            path=background_path,
            duration=duration,
            ffmpeg_bin=ffmpeg_bin,
            motion_style=str(state.get("motion_style", "") or ""),
            background_style=str(state.get("background_style", "") or ""),
        )

    draft_path = assemble_with_moviepy(
        state=state,
        output_dir=output_dir,
        background_path=background_path,
    )
    output_path = encode_delivery_copy(
        draft_path=draft_path,
        output_dir=output_dir,
        topic=str(state.get("topic", "reel")),
        ffmpeg_bin=ffmpeg_bin,
        srt_path=str(state.get("srt_path", "") or ""),
        state=state,
    )

    return MotionGraphicsResult(
        output_path=output_path,
        draft_path=draft_path,
        overlay_path="",
        render_pipeline="moviepy+ffmpeg",
        warnings=[],
    )


def create_motion_background_video(
    path: str,
    duration: float,
    ffmpeg_bin: str,
    motion_style: str = "",
    background_style: str = "",
) -> str:
    width = int(os.getenv("REEL_WIDTH", "1080"))
    height = int(os.getenv("REEL_HEIGHT", "1920"))
    fps = int(os.getenv("REEL_FPS", "30"))
    background_design = resolve_background_design(background_style, motion_style)
    bg_color, accent_a, accent_b, accent_c = background_design["palette"]
    filter_complex = background_design["filter"].format(width=width, height=height)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={bg_color}:s={width}x{height}:r={fps}:d={duration}",
        "-f",
        "lavfi",
        "-i",
        f"color=c={accent_a}:s=460x460:r={fps}:d={duration}",
        "-f",
        "lavfi",
        "-i",
        f"color=c={accent_b}:s=520x520:r={fps}:d={duration}",
        "-f",
        "lavfi",
        "-i",
        f"color=c={accent_c}:s=400x400:r={fps}:d={duration}",
        "-filter_complex",
        filter_complex,
        "-t",
        str(duration),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    if result.returncode != 0:
        stderr = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"Motion background generation failed: {stderr[-500:]}")
    return path


def render_topic_overlay(
    state: dict[str, Any],
    output_dir: Path,
    ffmpeg_bin: str,
    duration: float,
) -> str:
    width = int(os.getenv("REEL_WIDTH", "1080"))
    height = int(os.getenv("REEL_HEIGHT", "1920"))
    fps = int(os.getenv("REEL_FPS", "30"))
    title_font = os.getenv("REEL_TITLE_FONT", "Arial").replace("'", "")
    title_size = int(os.getenv("REEL_TITLE_SIZE", "82"))
    tag_font = os.getenv("REEL_TITLE_TAG_FONT", title_font).replace("'", "")
    tag_size = int(os.getenv("REEL_TITLE_TAG_SIZE", "34"))
    title_duration = min(float(os.getenv("REEL_TITLE_DURATION", "4.5")), duration)

    slug = slugify(str(state.get("topic", "reel")))
    overlay_path = output_dir / f"{slug}_topic_overlay.mov"
    title_text = wrap_topic_text(str(state.get("topic", "") or ""), max_chars=int(os.getenv("REEL_TITLE_MAX_CHARS", "15")))
    escaped_title = escape_drawtext(title_text)
    label_text = escape_drawtext(os.getenv("REEL_TITLE_LABEL", "AI EXPLAINED"))

    title_alpha = (
        f"'if(lt(t,0.15),0,"
        f"if(lt(t,0.85),(t-0.15)/0.70,"
        f"if(lt(t,{max(0.95, title_duration - 0.80):.2f}),1,"
        f"if(lt(t,{title_duration:.2f}),({title_duration:.2f}-t)/0.80,0))))'"
    )
    title_y = "'h*0.22-70*exp(-3*t)'"
    label_alpha = (
        f"'if(lt(t,0.00),0,"
        f"if(lt(t,0.55),t/0.55,"
        f"if(lt(t,{max(0.75, title_duration - 0.95):.2f}),1,"
        f"if(lt(t,{title_duration:.2f}),({title_duration:.2f}-t)/0.95,0))))'"
    )

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black@0.0:s={width}x{height}:r={fps}:d={duration}",
        "-vf",
        (
            "format=rgba,"
            f"drawtext=text='{label_text}':font='{tag_font}':fontsize={tag_size}:"
            "fontcolor=#9FDBFF:"
            "x='(w-text_w)/2':"
            "y='h*0.14':"
            f"alpha={label_alpha},"
            "drawbox="
            "x='w*0.24':"
            "y='h*0.18':"
            "w='w*0.52':"
            "h=3:"
            "color=white@0.20:"
            "t=fill:"
            f"enable='between(t,0,{title_duration:.2f})',"
            f"drawtext=text='{escaped_title}':font='{title_font}':fontsize={title_size}:"
            "fontcolor=white:"
            "line_spacing=18:"
            "x='(w-text_w)/2':"
            f"y={title_y}:"
            f"alpha={title_alpha}"
        ),
        "-c:v",
        "qtrle",
        overlay_path.as_posix(),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    if result.returncode != 0:
        stderr = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"Topic overlay render failed: {stderr[-500:]}")
    return str(overlay_path)


def assemble_with_moviepy(
    state: dict[str, Any],
    output_dir: Path,
    background_path: str,
) -> str:
    VideoFileClip, AudioFileClip, CompositeAudioClip, CompositeVideoClip, vfx = import_moviepy()

    duration = float(state.get("duration", 30) or 30)
    width = int(os.getenv("REEL_WIDTH", "1080"))
    height = int(os.getenv("REEL_HEIGHT", "1920"))
    fps = int(os.getenv("REEL_FPS", "30"))
    music_volume = float(os.getenv("REEL_MUSIC_VOLUME", "0.10"))
    voice_volume = float(os.getenv("REEL_VOICE_VOLUME", "1.6"))
    slug = slugify(str(state.get("topic", "reel")))
    draft_path = output_dir / f"reel_{slug}_draft.mp4"

    voice_audio = str(state.get("voice_audio_path", "") or "")
    music_path = str(state.get("music_path", "") or "")

    bg_clip = load_video_clip(VideoFileClip, background_path, has_mask=False)
    voice_clip = AudioFileClip(voice_audio) if voice_audio and Path(voice_audio).exists() else None
    music_clip = AudioFileClip(music_path) if music_path and Path(music_path).exists() else None
    composite = None

    try:
        bg_clip = prepare_background_clip(bg_clip, duration, width, height, vfx)
        bg_clip = remove_audio(bg_clip)
        composite = CompositeVideoClip([bg_clip], size=(width, height))
        composite = set_duration(composite, duration)

        audio_layers = []
        if voice_clip is not None:
            audio_layers.append(set_volume(trim_audio(voice_clip, duration), voice_volume))
        if music_clip is not None:
            music_clip = loop_audio_if_needed(music_clip, duration)
            audio_layers.append(set_volume(trim_audio(music_clip, duration), music_volume))
        if audio_layers:
            audio_track = CompositeAudioClip(audio_layers) if len(audio_layers) > 1 else audio_layers[0]
            composite = set_audio(composite, audio_track)

        write_kwargs = {
            "fps": fps,
            "codec": "libx264",
            "audio_codec": "aac",
            "ffmpeg_params": ["-movflags", "+faststart"],
            "logger": None,
        }
        composite.write_videofile(str(draft_path), **write_kwargs)
    finally:
        for clip in (bg_clip, voice_clip, music_clip, composite):
            close_clip(clip)

    return str(draft_path)


def encode_delivery_copy(
    draft_path: str,
    output_dir: Path,
    topic: str,
    ffmpeg_bin: str,
    srt_path: str = "",
    state: dict[str, Any] | None = None,
) -> str:
    final_path = output_dir / f"reel_{slugify(topic)}.mp4"
    vf_parts = []

    if state is not None:
        vf_parts.append(build_topic_intro_filter(state))

    if os.getenv("REEL_BURN_SUBTITLES", "false").lower().strip() in {"1", "true", "yes", "on"}:
        subtitle_filter = build_minimal_subtitle_filter(srt_path)
        if subtitle_filter:
            vf_parts.append(subtitle_filter)

    cmd = [ffmpeg_bin, "-y", "-i", draft_path]
    if vf_parts:
        cmd += ["-vf", ",".join(vf_parts)]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        os.getenv("REEL_FFMPEG_PRESET", "slow"),
        "-crf",
        os.getenv("REEL_FFMPEG_CRF", "20"),
        "-c:a",
        "aac",
        "-b:a",
        os.getenv("REEL_AUDIO_BITRATE", "192k"),
        "-ar",
        os.getenv("REEL_AUDIO_SAMPLE_RATE", "48000"),
        "-ac",
        os.getenv("REEL_AUDIO_CHANNELS", "2"),
        "-movflags",
        "+faststart",
        str(final_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    if result.returncode != 0:
        stderr = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"FFmpeg delivery encode failed: {stderr[-500:]}")
    return str(final_path)


def build_minimal_subtitle_filter(srt_path: str) -> str:
    if not srt_path or not Path(srt_path).exists():
        return ""

    sub_font = os.getenv("REEL_SUB_FONT", "Arial").replace("'", "")
    sub_size = int(os.getenv("REEL_SUB_SIZE", "40"))
    sub_margin_v = int(os.getenv("REEL_SUB_MARGIN_V", "92"))
    sub_margin_h = int(os.getenv("REEL_SUB_MARGIN_H", "72"))
    sub_outline = int(os.getenv("REEL_SUB_OUTLINE", "1"))
    sub_shadow = int(os.getenv("REEL_SUB_SHADOW", "0"))
    srt_escaped = escape_ffmpeg_path(srt_path)
    return (
        f"subtitles='{srt_escaped}'"
        f":force_style='FontName={sub_font},FontSize={sub_size},"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00101010,"
        "BackColour=&H00000000,Bold=0,Alignment=2,WrapStyle=2,"
        f"BorderStyle=1,MarginL={sub_margin_h},MarginR={sub_margin_h},"
        f"MarginV={sub_margin_v},Outline={sub_outline},Shadow={sub_shadow}'"
    )


def build_topic_intro_filter(state: dict[str, Any]) -> str:
    title_font = os.getenv("REEL_TITLE_FONT", "Arial").replace("'", "")
    title_size = int(os.getenv("REEL_TITLE_SIZE", "82"))
    title_duration = min(float(os.getenv("REEL_TITLE_DURATION", "4.5")), float(state.get("duration", 30) or 30))
    title_text = wrap_topic_text(str(state.get("topic", "") or ""), max_chars=int(os.getenv("REEL_TITLE_MAX_CHARS", "15")))
    escaped_title = escape_drawtext(title_text)
    title_alpha = (
        f"'if(lt(t,0.15),0,"
        f"if(lt(t,0.85),(t-0.15)/0.70,"
        f"if(lt(t,{max(0.95, title_duration - 0.80):.2f}),1,"
        f"if(lt(t,{title_duration:.2f}),({title_duration:.2f}-t)/0.80,0))))'"
    )
    return (
        f"drawtext=text='{escaped_title}':font='{title_font}':fontsize={title_size}:"
        "fontcolor=white:"
        "line_spacing=18:"
        "x='(w-text_w)/2':"
        "y='h*0.22-70*exp(-3*t)':"
        f"alpha={title_alpha}"
    )


def resolve_background_design(background_style: str, motion_style: str) -> dict[str, Any]:
    style = infer_background_style(background_style, motion_style)
    designs = {
        "neural_grid": {
            "palette": ("#09131f", "#0ea5e9@0.18", "#22c55e@0.14", "#f8fafc@0.10"),
            "filter": (
                "[0:v][1:v]overlay=x='90+55*sin(t*0.35)':y='140+75*cos(t*0.24)':format=auto[tmp1];"
                "[tmp1][2:v]overlay=x='W-w-120+70*cos(t*0.22)':y='H*0.36+85*sin(t*0.27)':format=auto[tmp2];"
                "[tmp2][3:v]overlay=x='W*0.18+45*sin(t*0.31)':y='H-h-250+60*cos(t*0.29)':format=auto,"
                "gblur=sigma=58,eq=contrast=1.05:saturation=1.15,"
                "drawgrid=width=120:height=120:thickness=1:color=white@0.045,noise=alls=4:allf=t"
            ),
        },
        "floating_cards": {
            "palette": ("#101827", "#38bdf8@0.12", "#ffffff@0.08", "#14b8a6@0.10"),
            "filter": (
                "[0:v][1:v]overlay=x='80+35*sin(t*0.22)':y='260+50*cos(t*0.18)':format=auto[tmp1];"
                "[tmp1][2:v]overlay=x='W-w-110+28*cos(t*0.20)':y='H*0.42+40*sin(t*0.19)':format=auto[tmp2];"
                "[tmp2][3:v]overlay=x='W*0.24+24*sin(t*0.26)':y='H-h-340+30*cos(t*0.17)':format=auto,"
                "gblur=sigma=42,eq=contrast=1.02:saturation=1.05,"
                "drawbox=x=90:y=210:w={width}-180:h=250:color=white@0.028:t=fill,"
                "drawbox=x=120:y=760:w={width}-240:h=210:color=white@0.024:t=fill,"
                "drawbox=x=150:y=1240:w={width}-300:h=240:color=white@0.022:t=fill"
            ),
        },
        "code_stream": {
            "palette": ("#07111a", "#22c55e@0.12", "#38bdf8@0.10", "#ffffff@0.05"),
            "filter": (
                "[0:v][1:v]overlay=x='110+18*sin(t*0.16)':y='130+65*t-65*floor(t/8)':format=auto[tmp1];"
                "[tmp1][2:v]overlay=x='W-w-140+15*cos(t*0.12)':y='220+70*t-70*floor(t/7)':format=auto[tmp2];"
                "[tmp2][3:v]overlay=x='W*0.46+14*sin(t*0.18)':y='340+55*t-55*floor(t/6)':format=auto,"
                "gblur=sigma=46,eq=contrast=1.03:saturation=1.10,"
                "drawgrid=width=96:height=96:thickness=1:color=#22c55e@0.040,"
                "noise=alls=5:allf=t"
            ),
        },
        "news_wall": {
            "palette": ("#151823", "#ef4444@0.12", "#38bdf8@0.09", "#f8fafc@0.06"),
            "filter": (
                "[0:v][1:v]overlay=x='50+20*sin(t*0.14)':y='180':format=auto[tmp1];"
                "[tmp1][2:v]overlay=x='W-w-60+18*cos(t*0.15)':y='760':format=auto[tmp2];"
                "[tmp2][3:v]overlay=x='110':y='H-h-320+14*sin(t*0.12)':format=auto,"
                "gblur=sigma=36,eq=contrast=1.04:saturation=1.08,"
                "drawbox=x=60:y=170:w={width}-120:h=200:color=white@0.025:t=fill,"
                "drawbox=x=60:y=430:w={width}-120:h=200:color=white@0.025:t=fill,"
                "drawbox=x=60:y=690:w={width}-120:h=200:color=white@0.025:t=fill,"
                "drawbox=x=60:y=950:w={width}-120:h=200:color=white@0.025:t=fill"
            ),
        },
        "cinematic_glow": {
            "palette": ("#10131f", "#8b5cf6@0.16", "#38bdf8@0.12", "#f59e0b@0.10"),
            "filter": (
                "[0:v][1:v]overlay=x='120+48*sin(t*0.19)':y='160+32*cos(t*0.15)':format=auto[tmp1];"
                "[tmp1][2:v]overlay=x='W-w-140+60*cos(t*0.13)':y='H*0.44+55*sin(t*0.14)':format=auto[tmp2];"
                "[tmp2][3:v]overlay=x='W*0.22+38*sin(t*0.17)':y='H-h-280+44*cos(t*0.16)':format=auto,"
                "gblur=sigma=68,eq=contrast=1.07:saturation=1.18,"
                "noise=alls=3:allf=t"
            ),
        },
        "playful_shapes": {
            "palette": ("#0b1722", "#f97316@0.14", "#14b8a6@0.14", "#facc15@0.10"),
            "filter": (
                "[0:v][1:v]overlay=x='70+95*sin(t*0.33)':y='180+82*cos(t*0.28)':format=auto[tmp1];"
                "[tmp1][2:v]overlay=x='W-w-100+85*cos(t*0.25)':y='H*0.48+90*sin(t*0.29)':format=auto[tmp2];"
                "[tmp2][3:v]overlay=x='W*0.20+72*sin(t*0.31)':y='H-h-260+78*cos(t*0.27)':format=auto,"
                "gblur=sigma=52,eq=contrast=1.05:saturation=1.20,"
                "noise=alls=4:allf=t"
            ),
        },
        "minimal_mesh": {
            "palette": ("#0f1720", "#38bdf8@0.08", "#ffffff@0.04", "#94a3b8@0.06"),
            "filter": (
                "[0:v][1:v]overlay=x='130+24*sin(t*0.12)':y='200+22*cos(t*0.10)':format=auto[tmp1];"
                "[tmp1][2:v]overlay=x='W-w-150+20*cos(t*0.11)':y='H*0.50+20*sin(t*0.10)':format=auto[tmp2];"
                "[tmp2][3:v]overlay=x='W*0.26+18*sin(t*0.13)':y='H-h-300+18*cos(t*0.12)':format=auto,"
                "gblur=sigma=34,eq=contrast=1.01:saturation=0.92,"
                "drawgrid=width=160:height=160:thickness=1:color=white@0.025"
            ),
        },
    }
    return designs[style]


def infer_background_style(background_style: str, motion_style: str) -> str:
    normalized = (background_style or "").lower().strip()
    allowed = {
        "neural_grid",
        "floating_cards",
        "code_stream",
        "news_wall",
        "cinematic_glow",
        "playful_shapes",
        "minimal_mesh",
    }
    if normalized in allowed:
        return normalized

    fallback_by_motion = {
        "smooth_parallax": "floating_cards",
        "cinematic_drift": "cinematic_glow",
        "punch_zoom": "news_wall",
        "energetic_sway": "playful_shapes",
        "static_lock": "minimal_mesh",
    }
    return fallback_by_motion.get((motion_style or "").lower().strip(), "neural_grid")


def import_moviepy():
    try:
        from moviepy import AudioFileClip, CompositeAudioClip, CompositeVideoClip, VideoFileClip, vfx
    except ImportError:
        from moviepy.editor import AudioFileClip, CompositeAudioClip, CompositeVideoClip, VideoFileClip, vfx
    return VideoFileClip, AudioFileClip, CompositeAudioClip, CompositeVideoClip, vfx


def load_video_clip(VideoFileClip, path: str, has_mask: bool):
    try:
        return VideoFileClip(path, has_mask=has_mask)
    except TypeError:
        return VideoFileClip(path)


def prepare_background_clip(clip, duration: float, width: int, height: int, vfx):
    clip = resize_clip(clip, width, height)
    return loop_clip(clip, duration, vfx)


def resize_clip(clip, width: int, height: int):
    for method_name in ("resized", "resize"):
        method = getattr(clip, method_name, None)
        if method is None:
            continue
        for kwargs in ({"new_size": (width, height)}, {"width": width, "height": height}):
            try:
                return method(**kwargs)
            except TypeError:
                continue
        try:
            return method((width, height))
        except TypeError:
            continue
    return clip


def loop_clip(clip, duration: float, vfx):
    clip_duration = float(getattr(clip, "duration", 0) or 0)
    if clip_duration <= 0:
        return set_duration(clip, duration)
    if clip_duration >= duration:
        return trim_to_duration(clip, duration)

    loop_effect = getattr(vfx, "Loop", None)
    if hasattr(clip, "with_effects") and loop_effect is not None:
        return clip.with_effects([loop_effect(duration=duration)])

    legacy_loop = getattr(vfx, "loop", None)
    if legacy_loop is not None and hasattr(clip, "fx"):
        return clip.fx(legacy_loop, duration=duration)

    return set_duration(clip, duration)


def loop_audio_if_needed(clip, duration: float):
    clip_duration = float(getattr(clip, "duration", 0) or 0)
    if clip_duration <= 0 or clip_duration >= duration:
        return clip
    if hasattr(clip, "audio_loop"):
        return clip.audio_loop(duration=duration)
    return clip


def trim_to_duration(clip, duration: float):
    for method_name in ("subclipped", "subclip"):
        method = getattr(clip, method_name, None)
        if method is None:
            continue
        try:
            return method(0, duration)
        except TypeError:
            continue
    return set_duration(clip, duration)


def trim_audio(clip, duration: float):
    return trim_to_duration(clip, duration)


def set_duration(clip, duration: float):
    for method_name in ("with_duration", "set_duration"):
        method = getattr(clip, method_name, None)
        if method is None:
            continue
        try:
            return method(duration)
        except TypeError:
            continue
    return clip


def set_position(clip, position):
    for method_name in ("with_position", "set_position"):
        method = getattr(clip, method_name, None)
        if method is None:
            continue
        try:
            return method(position)
        except TypeError:
            continue
    return clip


def set_audio(clip, audio):
    for method_name in ("with_audio", "set_audio"):
        method = getattr(clip, method_name, None)
        if method is None:
            continue
        try:
            return method(audio)
        except TypeError:
            continue
    return clip


def set_volume(clip, volume: float):
    for method_name in ("with_volume_scaled", "volumex"):
        method = getattr(clip, method_name, None)
        if method is None:
            continue
        try:
            return method(volume)
        except TypeError:
            continue
    return clip


def remove_audio(clip):
    method = getattr(clip, "without_audio", None)
    if method is not None:
        return method()
    return set_audio(clip, None)


def close_clip(clip):
    if clip is not None and hasattr(clip, "close"):
        clip.close()


def wrap_topic_text(text: str, max_chars: int = 15) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    lines = textwrap.wrap(clean, width=max_chars, break_long_words=False, break_on_hyphens=False)
    return "\n".join(lines[:3]) if lines else clean


def slugify(value: str) -> str:
    chars = []
    for ch in value.lower():
        if ch.isalnum() or "\u0980" <= ch <= "\u09ff":
            chars.append(ch)
        else:
            chars.append("_")
    slug = re.sub(r"_+", "_", "".join(chars)).strip("_")
    return slug[:30] or "reel"


def escape_drawtext(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace(":", r"\:")
        .replace("'", r"\'")
        .replace("%", r"\%")
        .replace("\n", r"\n")
    )


def escape_ffmpeg_path(path: str) -> str:
    return path.replace("\\", "/").replace(":", "\\\\:")
