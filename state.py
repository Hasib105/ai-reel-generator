"""
state.py — LangGraph State Schema for AI Reel Generator

This defines the shared state object that flows through every node
in the LangGraph pipeline.
"""

import os
from typing import TypedDict, Optional, List, Annotated, Literal
import operator


# Valid style options
VALID_STYLES = ("viral", "educational", "storytelling", "cinematic", "news", "comedy", "motivational", "history", "auto")
VALID_RENDERERS = ("auto", "hybrid", "ffmpeg")
VALID_IMAGE_SOURCES = ("auto", "google", "tavily", "none")
VALID_INPUT_MODES = ("topic", "script", "audio")
StyleType = Literal["viral", "educational", "storytelling", "cinematic", "news", "comedy", "motivational", "history", "auto"]
RendererType = Literal["auto", "hybrid", "ffmpeg"]


def _contains_bangla_text(value: str) -> bool:
    return any("\u0980" <= ch <= "\u09ff" for ch in value or "")


def _normalize_language(language: str, topic: str) -> str:
    raw = (language or "english").lower().strip()
    if raw in {"bangla", "bengali", "bn", "bn-bd"}:
        return "bangla"
    if raw in {"english", "en"} and _contains_bangla_text(topic):
        return "bangla"
    return raw


class ReelState(TypedDict):
    """
    Complete state object for the reel generation pipeline.
    Every LangGraph node reads from and writes to this object.
    """

    # ── Input ─────────────────────────────────────────────────
    job_id: str                         # API job id, empty for CLI runs
    topic: str                          # User-provided topic
    input_mode: str                     # topic | script | audio
    source_script: str                  # User-pasted script, if provided
    source_audio_path: Optional[str]    # Uploaded narration audio, if provided
    source_audio_filename: str          # Original uploaded audio filename
    style: str                          # "educational" | "viral" | "storytelling"
    duration: float                     # Topic target seconds; script/audio modes use audio length
    language: str                       # "en" / "bn" / etc.
    renderer: str                       # Requested renderer: auto | hybrid | ffmpeg
    audio_enabled: bool                 # Whether to generate/use narration audio
    image_source: str                   # auto | google | tavily | none
    prefer_ai_images: bool              # Bias image search toward AI-generated/digital art visuals
    image_search_query: str             # Optional override for image search
    generated_image_query: str          # AI/fallback query derived from the final script
    image_urls: List[str]               # Source image URLs (if fetched)
    image_paths: List[str]              # Downloaded image file paths
    latest_news: bool                   # Auto-select one current news topic
    news_query: str                     # Broad query used to discover today's news
    news_country: str                   # Optional Tavily country filter
    selected_news_topic: str            # One chosen story/topic for the reel
    news_sources: List[dict]            # Source stories used to choose the topic

    # ── Research (Tavily) ──────────────────────────────────────
    research_results: List[dict]        # Raw Tavily search results
    research_summary: str               # Condensed research for Gemini

    # ── Script (Gemini) ───────────────────────────────────────
    hook: str                           # First 3-second hook line
    script: str                         # Full voiceover script
    subtitles: List[dict]               # [{start, end, text}, ...]
    segments: List[dict]                # AI scene segments [{text, voiceover, duration, animation, delay_before}, ...]
    caption: str                        # Instagram/TikTok caption
    hashtags: List[str]                 # Relevant hashtags
    cta: str                            # Call-to-action line
    motion_style: str                   # AI-selected camera motion style
    background_style: str               # AI-selected local motion background design

    # ── Assets ────────────────────────────────────────────────
    video_query: str                    # Search query for stock video
    background_video_path: Optional[str]
    voice_audio_path: Optional[str]
    music_path: Optional[str]
    srt_path: Optional[str]             # Subtitle file path

    # ── Output ────────────────────────────────────────────────
    output_path: Optional[str]          # Final reel file path
    thumbnail_path: Optional[str]
    motion_graphics_path: Optional[str] # Generated motion-graphics asset path
    render_pipeline: str                # Actual stack used to render the reel

    # ── Pipeline control ──────────────────────────────────────
    errors: Annotated[List[str], operator.add]
    current_step: str
    completed: bool


def create_initial_state(
    topic: str,
    style: str = "auto",
    duration: float = 30,
    language: str = "english",
    renderer: str = "auto",
    audio_enabled: bool = True,
    image_source: str = "auto",
    prefer_ai_images: bool = False,
    image_query: str = "",
    latest_news: bool = False,
    news_query: str = "",
    news_country: str = "",
    input_mode: str = "topic",
    source_script: str = "",
    source_audio_path: Optional[str] = None,
    source_audio_filename: str = "",
    job_id: str = "",
) -> ReelState:
    """
    Factory function to create a properly initialized ReelState.

    Args:
        topic: The reel topic
        style: One of 'viral', 'educational', 'storytelling'
        duration: Topic target duration in seconds (15-60). Script/audio modes are later driven by audio length.
        language: Language for TTS
        image_source: Background image source (auto | google | tavily | none)
        image_query: Optional override for image search query
        latest_news: Auto-pick one topic from today's latest news
        news_query: Broad news discovery query
        news_country: Optional Tavily country filter

    Returns:
        A fully initialized ReelState dictionary
    """
    clean_topic = (topic or "").strip()
    clean_source_script = (source_script or "").strip()
    clean_source_audio_path = (source_audio_path or "").strip() or None

    normalized_input_mode = (input_mode or "topic").lower().strip()
    if normalized_input_mode not in VALID_INPUT_MODES:
        normalized_input_mode = "topic"
    if clean_source_audio_path:
        normalized_input_mode = "audio"
    elif clean_source_script:
        normalized_input_mode = "script"

    if not clean_topic:
        if clean_source_audio_path:
            clean_topic = "Uploaded audio reel"
        elif clean_source_script:
            clean_topic = "Custom script reel"
        else:
            clean_topic = "Untitled reel"

    # Validate and normalize style
    normalized_style = style.lower().strip()
    if normalized_style not in VALID_STYLES:
        normalized_style = "auto"  # Default to auto so AI suggests it

    try:
        duration_value = float(duration)
    except (TypeError, ValueError):
        duration_value = 30.0

    if normalized_input_mode == "topic":
        duration_value = max(15.0, min(60.0, duration_value))
    else:
        duration_value = max(1.0, duration_value)

    normalized_renderer = (renderer or os.getenv("REEL_RENDERER", "auto")).lower().strip()
    if normalized_renderer not in VALID_RENDERERS:
        normalized_renderer = "auto"

    normalized_image_source = (image_source or os.getenv("REEL_IMAGE_SOURCE", "auto")).lower().strip()
    if normalized_image_source not in VALID_IMAGE_SOURCES:
        normalized_image_source = "auto"

    image_query = (image_query or "").strip()

    return ReelState(
        job_id=(job_id or "").strip(),
        topic=clean_topic,
        input_mode=normalized_input_mode,
        source_script=clean_source_script,
        source_audio_path=clean_source_audio_path,
        source_audio_filename=(source_audio_filename or "").strip(),
        style=normalized_style,
        duration=duration_value,
        language=_normalize_language(language, clean_topic),
        renderer=normalized_renderer,
        audio_enabled=audio_enabled,
        image_source=normalized_image_source,
        prefer_ai_images=bool(prefer_ai_images),
        image_search_query=image_query,
        generated_image_query="",
        image_urls=[],
        image_paths=[],
        latest_news=latest_news,
        news_query=(news_query or os.getenv("LATEST_NEWS_QUERY", "")).strip(),
        news_country=(news_country or os.getenv("LATEST_NEWS_COUNTRY", "")).strip(),
        selected_news_topic="",
        news_sources=[],
        research_results=[],
        research_summary="",
        hook="",
        script="",
        subtitles=[],
        segments=[],
        caption="",
        hashtags=[],
        cta="",
        motion_style="",
        background_style="",
        video_query="",
        background_video_path=None,
        voice_audio_path=None,
        music_path=None,
        srt_path=None,
        output_path=None,
        thumbnail_path=None,
        motion_graphics_path=None,
        render_pipeline="pending",
        errors=[],
        current_step="starting",
        completed=False,
    )
