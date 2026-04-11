"""
state.py — LangGraph State Schema for AI Reel Generator

This defines the shared state object that flows through every node
in the LangGraph pipeline.
"""

import os
from typing import TypedDict, Optional, List, Annotated, Literal
import operator


# Valid style options
VALID_STYLES = ("viral", "educational", "storytelling", "cinematic", "news", "comedy", "motivational", "auto")
VALID_RENDERERS = ("auto", "hybrid", "ffmpeg")
StyleType = Literal["viral", "educational", "storytelling", "cinematic", "news", "comedy", "motivational", "auto"]
RendererType = Literal["auto", "hybrid", "ffmpeg"]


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
) -> ReelState:
    """
    Factory function to create a properly initialized ReelState.

    Args:
        topic: The reel topic
        style: One of 'viral', 'educational', 'storytelling'
        duration: Target duration in seconds (15-60)
        language: Language for TTS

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

    return ReelState(
        topic=topic,
        style=normalized_style,
        duration=clamped_duration,
        language=language.lower().strip(),
        renderer=normalized_renderer,
        audio_enabled=audio_enabled,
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
