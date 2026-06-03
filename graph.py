"""
graph.py — LangGraph Pipeline for AI Reel Generator

Builds and compiles the state graph:

  [news_topic] → [research] → [script] → [tts] → [video_search]
                                                        ↓
                                                      [ffmpeg] → [thumbnail]

Uses conditional edges so failures in optional steps
(research, video_search) don't break the pipeline.
"""

from langgraph.graph import StateGraph, END

from state import ReelState
from nodes import (
    news_topic_node,
    research_node,
    script_node,
    tts_node,
    video_search_node,
    ffmpeg_node,
    thumbnail_node,
)


def should_continue_after_ffmpeg(state: ReelState) -> str:
    """If FFmpeg succeeded, extract thumbnail. Otherwise end."""
    if state.get("current_step") == "ffmpeg_failed":
        return "end"
    return "thumbnail"


def build_graph():
    """Build and compile the LangGraph reel generation pipeline."""

    g = StateGraph(ReelState)

    # Register all nodes
    g.add_node("news_topic",   news_topic_node)
    g.add_node("research",     research_node)
    g.add_node("script",       script_node)
    g.add_node("tts",          tts_node)
    g.add_node("video_search", video_search_node)
    g.add_node("ffmpeg",       ffmpeg_node)
    g.add_node("thumbnail",    thumbnail_node)

    # Linear flow with one conditional branch
    g.set_entry_point("news_topic")
    g.add_edge("news_topic",   "research")
    g.add_edge("research",     "script")
    g.add_edge("script",       "tts")
    g.add_edge("tts",          "video_search")
    g.add_edge("video_search", "ffmpeg")

    g.add_conditional_edges(
        "ffmpeg",
        should_continue_after_ffmpeg,
        {"thumbnail": "thumbnail", "end": END},
    )
    g.add_edge("thumbnail", END)

    return g.compile()


# Singleton — import this everywhere
reel_graph = build_graph()
