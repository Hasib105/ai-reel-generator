"""
state.py — LangGraph State Schema for AI Reel Generator

This defines the shared state object that flows through every node
in the LangGraph pipeline.
"""

from typing import TypedDict, Optional, List, Annotated
import operator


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
