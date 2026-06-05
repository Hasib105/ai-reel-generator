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
    topic: str                          # User-provided topic
    style: str                          # "educational" | "viral" | "storytelling"
    duration: int                       # Target seconds (15 / 30 / 60)
    language: str                       # "en" / "bn" / etc.
    renderer: str                       # Requested renderer: auto | hybrid | ffmpeg
    audio_enabled: bool                 # Whether to generate/use narration audio
    image_source: str                   # auto | google | tavily | none
    image_search_query: str             # Optional override for image search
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
    duration: int = 30,
    language: str = "english",
    renderer: str = "auto",
    audio_enabled: bool = True,
    image_source: str = "auto",
    image_query: str = "",
    latest_news: bool = False,
    news_query: str = "",
    news_country: str = "",
) -> ReelState:
    """
    Factory function to create a properly initialized ReelState.

    Args:
        topic: The reel topic
        style: One of 'viral', 'educational', 'storytelling'
        duration: Target duration in seconds (15-60)
        language: Language for TTS
        image_source: Background image source (auto | google | tavily | none)
        image_query: Optional override for image search query
        latest_news: Auto-pick one topic from today's latest news
        news_query: Broad news discovery query
        news_country: Optional Tavily country filter

    Returns:
        A fully initialized ReelState dictionary
    """
    # Validate and normalize style
    normalized_style = style.lower().strip()
    if normalized_style not in VALID_STYLES:
        normalized_style = "auto"  # Default to auto so AI suggests it

    # Clamp duration to valid range
    clamped_duration = max(15, min(60, duration))

    normalized_renderer = (renderer or os.getenv("REEL_RENDERER", "auto")).lower().strip()
    if normalized_renderer not in VALID_RENDERERS:
        normalized_renderer = "auto"

    normalized_image_source = (image_source or os.getenv("REEL_IMAGE_SOURCE", "auto")).lower().strip()
    if normalized_image_source not in VALID_IMAGE_SOURCES:
        normalized_image_source = "auto"

    image_query = (image_query or "").strip()

    return ReelState(
        topic=topic,
        style=normalized_style,
        duration=clamped_duration,
        language=_normalize_language(language, topic),
        renderer=normalized_renderer,
        audio_enabled=audio_enabled,
        image_source=normalized_image_source,
        image_search_query=image_query,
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
