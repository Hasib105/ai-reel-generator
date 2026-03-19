"""
state.py — LangGraph State Schema for AI Reel Generator

This defines the shared state object that flows through every node
in the LangGraph pipeline.
"""

from typing import TypedDict, Optional, List, Annotated, Literal
import operator


# Valid style options
VALID_STYLES = ("viral", "educational", "storytelling", "cinematic", "news", "comedy", "motivational", "auto")
StyleType = Literal["viral", "educational", "storytelling", "cinematic", "news", "comedy", "motivational", "auto"]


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

    # ── Assets ────────────────────────────────────────────────
    video_query: str                    # Search query for stock video
    background_video_path: Optional[str]
    voice_audio_path: Optional[str]
    music_path: Optional[str]
    srt_path: Optional[str]             # Subtitle file path

    # ── Output ────────────────────────────────────────────────
    output_path: Optional[str]          # Final reel file path
    thumbnail_path: Optional[str]

    # ── Pipeline control ──────────────────────────────────────
    errors: Annotated[List[str], operator.add]
    current_step: str
    completed: bool


def create_initial_state(
    topic: str,
    style: str = "auto",
    duration: int = 30,
    language: str = "english",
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

    return ReelState(
        topic=topic,
        style=normalized_style,
        duration=clamped_duration,
        language=language.lower().strip(),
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
        video_query="",
        background_video_path=None,
        voice_audio_path=None,
        music_path=None,
        srt_path=None,
        output_path=None,
        thumbnail_path=None,
        errors=[],
        current_step="starting",
        completed=False,
    )
