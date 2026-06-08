"""
nodes.py — All LangGraph Node Functions

Each function is a node in the graph:
  1. research_node       → Internet search for topic context
  2. script_node         → Groq generates hook/script/captions
  3. tts_node            → Groq Orpheus converts script to voice
  4. video_search_node   → Image slideshow or local motion background
  5. ffmpeg_node         → Merges everything into a final reel
  6. thumbnail_node      → Extracts thumbnail frame
"""

import os
import re
import json
import io
import shutil
import subprocess
import base64
import tempfile
import wave
import hashlib
import math
import textwrap
import time
import asyncio
import threading
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import requests
from google import genai
from google.genai import types
from rich.console import Console

from config import settings
from models import ImageQueryOutput, NewsSelectionOutput, ScriptOutput
from motion_graphics import (
    create_motion_background_video,
    slugify,
)
from state import ReelState, VALID_STYLES


class SafeConsole(Console):
    """Rich console that tolerates Windows terminals without UTF-8 output."""

    def print(self, *objects, **kwargs):
        encoding = getattr(self.file, "encoding", None) or "utf-8"
        safe_objects = []
        for obj in objects:
            if isinstance(obj, str):
                safe_objects.append(obj.encode(encoding, "replace").decode(encoding))
            else:
                safe_objects.append(obj)
        super().print(*safe_objects, **kwargs)


console = SafeConsole()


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


def _normalize_image_source(state: ReelState) -> str:
    """Normalize requested image source for backgrounds."""
    raw = str(state.get("image_source") or settings.reel_image_source or "auto").lower().strip()
    if raw not in {"auto", "google", "tavily", "none"}:
        return "auto"
    return raw


def _contains_bangla_text(value: str) -> bool:
    return any("\u0980" <= ch <= "\u09ff" for ch in value or "")


def _is_bangla_language(state: ReelState) -> bool:
    language = str(state.get("language", "english") or "english").lower().strip()
    return language in {"bangla", "bengali", "bn", "bn-bd"} or _contains_bangla_text(str(state.get("topic", "")))


def _text_overlays_enabled() -> bool:
    """Whether to burn generated segment text onto the final video."""
    return os.getenv("REEL_TEXT_OVERLAYS", "false").lower().strip() in {"1", "true", "yes", "on"}


def _can_use_google_images() -> bool:
    return bool(settings.google_cse_api_key and settings.google_cse_cx)


def _can_use_tavily_images() -> bool:
    return bool(os.getenv("TAVILY_API_KEY"))


def _query_from_context_text(text: str, max_words: int = 10) -> str:
    clean = re.sub(r"\s+", " ", text or "").strip()
    if not clean:
        return ""

    words = re.findall(r"[\w\u0980-\u09ff]+", clean, flags=re.UNICODE)
    stop_words = {
        "the", "and", "for", "with", "this", "that", "from", "into", "your",
        "you", "are", "was", "were", "will", "have", "has", "had", "but",
        "not", "all", "can", "why", "how", "what", "when", "where", "then",
        "now", "more", "about", "follow", "like", "share", "comment",
    }
    selected: list[str] = []
    seen: set[str] = set()
    for word in words:
        normalized = word.lower()
        if len(normalized) < 3 or normalized in stop_words or normalized in seen:
            continue
        selected.append(word)
        seen.add(normalized)
        if len(selected) >= max_words:
            break
    return " ".join(selected)


def _ai_image_query_from_script(state: ReelState) -> str:
    script_text = str(state.get("source_script") or "").strip()
    if not script_text or not settings.groq_api_key:
        return ""

    try:
        from prompts import get_image_query_prompt

        chunks = _split_provided_script(script_text)[:8]
        prompt = get_image_query_prompt(
            topic=str(state.get("topic") or ""),
            style=str(state.get("style") or "auto"),
            script_text=script_text,
            segment_lines=chunks,
            prefer_ai=bool(state.get("prefer_ai_images")),
            schema_json=json.dumps(ImageQueryOutput.model_json_schema(), ensure_ascii=False),
        )
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.groq_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.groq_script_model,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
                "temperature": 0.2,
                "max_completion_tokens": 500,
            },
            timeout=45,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Groq image query failed: {response.status_code} {response.text[:200]}")

        raw = str(response.json().get("choices", [{}])[0].get("message", {}).get("content", "") or "").strip()
        query = ImageQueryOutput.model_validate_json(raw).query.strip()
        return query
    except Exception as exc:
        console.print(f"[yellow]Image keyword AI unavailable ({exc}); using local keyword fallback[/yellow]")
        return ""


def _resolve_image_query(state: ReelState) -> str:
    query = (state.get("image_search_query") or "").strip()
    if query:
        return query
    query = (state.get("generated_image_query") or "").strip()
    if query:
        return query
    query = (state.get("video_query") or "").strip()
    if query:
        return query
    script_query = _ai_image_query_from_script(state)
    if script_query:
        return script_query
    script_context = _query_from_context_text(str(state.get("source_script") or ""))
    if script_context:
        return script_context
    filename = Path(str(state.get("source_audio_filename") or "")).stem.strip()
    if filename:
        return filename.replace("_", " ").replace("-", " ")
    return str(state.get("topic", "")).strip()


def _google_image_search(query: str, max_results: int = 8) -> list[str]:
    """Fetch image URLs from Google Custom Search JSON API."""
    api_key = settings.google_cse_api_key
    cx = settings.google_cse_cx
    if not api_key or not cx:
        raise RuntimeError("Google CSE credentials are not configured")

    num = max(1, min(int(max_results), 10))
    safe = (settings.google_cse_safe or "active").lower().strip()
    img_size = (settings.google_cse_img_size or "large").lower().strip()
    img_type = (settings.google_cse_img_type or "photo").lower().strip()
    rights = (settings.google_cse_rights or "").strip()

    params = {
        "key": api_key,
        "cx": cx,
        "q": query,
        "searchType": "image",
        "num": num,
        "safe": safe,
        "imgSize": img_size,
        "imgType": img_type,
    }
    if rights:
        params["rights"] = rights

    response = requests.get("https://www.googleapis.com/customsearch/v1", params=params, timeout=20)
    if response.status_code != 200:
        raise RuntimeError(f"Google image search failed: {response.status_code} {response.text[:200]}")

    payload = response.json()
    items = payload.get("items", []) or []
    urls = [item.get("link") for item in items if item.get("link")]
    return [u for u in urls if isinstance(u, str) and u.startswith("http")]


def _extract_image_urls(payload: dict) -> list[str]:
    urls: list[str] = []
    images = payload.get("images") or []
    if isinstance(images, list):
        for item in images:
            if isinstance(item, str):
                urls.append(item)
            elif isinstance(item, dict):
                for key in ("url", "image_url", "link"):
                    value = item.get(key)
                    if value:
                        urls.append(value)

    results = payload.get("results") or []
    if isinstance(results, list):
        for item in results:
            if isinstance(item, dict):
                for key in ("image_url", "image", "thumbnail", "thumbnail_url"):
                    value = item.get(key)
                    if value:
                        urls.append(value)

    return [u for u in urls if isinstance(u, str) and u.startswith("http")]


def _tavily_image_search(query: str, max_results: int = 8) -> list[str]:
    """Fetch image URLs via Tavily search results when available."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("Tavily API key is not configured")

    from tavily import TavilyClient
    client = TavilyClient(api_key=api_key)

    try:
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
            include_images=True,
        )
    except TypeError:
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
        )

    if not isinstance(response, dict):
        return []
    return _extract_image_urls(response)


def _guess_image_extension(content_type: str, url: str) -> str:
    if content_type:
        content_type = content_type.split(";")[0].strip().lower()
    mapping = {
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
    }
    if content_type in mapping:
        return mapping[content_type]

    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        return ".jpg" if suffix == ".jpeg" else suffix
    return ".jpg"


def _download_images(image_urls: list[str], output_dir: Path, max_images: int) -> list[str]:
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(os.getenv("REEL_IMAGE_MAX_BYTES", "5242880"))
    headers = {"User-Agent": "Mozilla/5.0 (compatible; AI-Reel-Generator/1.0)"}

    downloaded = []
    for idx, url in enumerate(image_urls):
        if len(downloaded) >= max_images:
            break
        try:
            resp = requests.get(url, stream=True, headers=headers, timeout=20)
            if resp.status_code != 200:
                continue
            content_type = (resp.headers.get("content-type") or "").lower()
            if not content_type.startswith("image/"):
                continue
            content_len = resp.headers.get("content-length")
            if content_len and int(content_len) > max_bytes:
                continue

            ext = _guess_image_extension(content_type, url)
            name_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:10]
            file_name = f"img_{idx+1}_{name_hash}{ext}"
            file_path = images_dir / file_name

            total = 0
            with open(file_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=256 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        break
                    f.write(chunk)

            if total == 0 or total > max_bytes:
                if file_path.exists():
                    file_path.unlink(missing_ok=True)
                continue

            downloaded.append(str(file_path))
        except Exception:
            continue

    return downloaded


def _build_photo_motion_filter(motion: str, duration: float, fps: int, width: int, height: int) -> str:
    """Create a stable, eased Ken Burns move from an overscaled source image."""
    frames = max(1, int(duration * fps))
    last_frame = max(1, frames - 1)
    progress = f"min(1,on/{last_frame})"
    ease = f"({progress}*{progress}*(3-2*{progress}))"
    render_scale = max(2, int(os.getenv("REEL_IMAGE_RENDER_SCALE", "2")))
    render_width = width * render_scale
    render_height = height * render_scale

    if motion == "zoom_out":
        zoom_expr = f"1.10-0.10*{ease}"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "pan_left":
        zoom_expr = "1.08"
        x_expr = f"(iw-iw/zoom)*(1-{ease})"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "pan_right":
        zoom_expr = "1.08"
        x_expr = f"(iw-iw/zoom)*{ease}"
        y_expr = "ih/2-(ih/zoom/2)"
    else:
        zoom_expr = f"1.0+0.10*{ease}"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"

    return (
        f"scale={render_width}:{render_height}:force_original_aspect_ratio=increase,"
        f"crop={render_width}:{render_height},"
        "format=yuv420p,"
        f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':"
        f"d={frames}:s={width}x{height}:fps={fps},"
        "setsar=1"
    )


def create_image_slideshow_video(
    image_paths: list[str],
    output_path: str,
    duration: float,
    ffmpeg_bin: str,
) -> str:
    """Create a smoothly animated image slideshow with gentle transitions."""
    if not image_paths:
        raise RuntimeError("No images available to build slideshow")

    width = int(os.getenv("REEL_WIDTH", "1080"))
    height = int(os.getenv("REEL_HEIGHT", "1920"))
    fps = int(os.getenv("REEL_FPS", "30"))

    image_duration = max(0.1, float(os.getenv("REEL_IMAGE_SECONDS", "5")))
    image_count = max(1, math.ceil(float(duration) / image_duration))
    selected_paths = [image_paths[idx % len(image_paths)] for idx in range(image_count)]
    transition = min(
        float(os.getenv("REEL_IMAGE_TRANSITION_SECONDS", "0.8")),
        image_duration * 0.25,
    )
    motion_sequence = ("zoom_in", "pan_left", "zoom_out", "pan_right")
    transition_sequence = ("fade", "smoothleft", "fade", "smoothright")

    input_args: list[str] = []
    filter_parts: list[str] = []

    for idx, path in enumerate(selected_paths):
        clip_duration = image_duration + transition
        input_args += ["-loop", "1", "-t", f"{clip_duration:.2f}", "-i", path]
        photo_filter = _build_photo_motion_filter(
            motion_sequence[idx % len(motion_sequence)],
            clip_duration,
            fps,
            width,
            height,
        )
        filter_parts.append(f"[{idx}:v]{photo_filter}[v{idx}]")

    current_label = "v0"
    xfade_parts: list[str] = []
    if image_count > 1:
        for idx in range(1, image_count):
            offset = idx * image_duration
            transition_name = transition_sequence[(idx - 1) % len(transition_sequence)]
            xfade_parts.append(
                f"[{current_label}][v{idx}]"
                f"xfade=transition={transition_name}:duration={transition:.3f}:offset={offset:.3f}[x{idx}]"
            )
            current_label = f"x{idx}"

    filter_complex = ";".join(filter_parts + xfade_parts)

    cmd = [ffmpeg_bin, "-y", *input_args]
    if filter_complex:
        cmd += ["-filter_complex", filter_complex, "-map", f"[{current_label}]"]
    cmd += [
        "-t",
        f"{duration:.2f}",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        output_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    if result.returncode != 0:
        stderr = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"Image slideshow render failed: {stderr[-500:]}")

    return output_path


# ─────────────────────────────────────────────────────────────
# 0. LATEST NEWS NODE  (Pick one current news story)
# ─────────────────────────────────────────────────────────────

def _compact_news_result(result: dict) -> dict:
    """Keep only source fields useful for topic selection and script context."""
    return {
        "title": str(result.get("title", "") or "").strip(),
        "url": str(result.get("url", "") or "").strip(),
        "content": str(result.get("content", "") or "").strip()[:500],
        "published_date": str(result.get("published_date", "") or "").strip(),
        "score": result.get("score"),
    }


def _format_news_candidates(results: list[dict], limit: int = 10) -> str:
    lines = []
    for idx, result in enumerate(results[:limit], 1):
        title = result.get("title", "")
        content = result.get("content", "")
        published = result.get("published_date", "")
        url = result.get("url", "")
        lines.append(
            f"{idx}. {title}\n"
            f"   Published: {published or 'unknown'}\n"
            f"   Summary: {content}\n"
            f"   URL: {url}"
        )
    return "\n".join(lines)


def _parse_news_selection(raw: str) -> NewsSelectionOutput:
    raw = str(raw or "").strip()
    try:
        return NewsSelectionOutput.model_validate_json(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            raise
        return NewsSelectionOutput.model_validate_json(match.group(0))


def _news_context_block(state: ReelState) -> str:
    if not state.get("latest_news"):
        return ""

    parts = []
    selected = (state.get("selected_news_topic") or "").strip()
    if selected:
        parts.append(f"Selected latest-news topic: {selected}")

    sources = state.get("news_sources", []) or []
    if sources:
        parts.append("Sources considered for the selected story:")
        for idx, source in enumerate(sources[:5], 1):
            title = source.get("title", "")
            content = str(source.get("content", "") or "")[:250]
            url = source.get("url", "")
            published = source.get("published_date", "")
            parts.append(f"[News {idx}] {title} ({published}) {content} {url}".strip())

    return "\n".join(parts)


def _select_news_with_groq(query: str, results: list[dict]) -> NewsSelectionOutput:
    from prompts import get_news_selection_prompt
    today = date.today().isoformat()
    prompt = get_news_selection_prompt(
        today_date=today,
        query=query,
        formatted_news_candidates=_format_news_candidates(results, limit=10),
        schema_json=json.dumps(NewsSelectionOutput.model_json_schema(), ensure_ascii=False)
    )

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {settings.groq_api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": settings.groq_script_model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
            "max_completion_tokens": 900,
        },
        timeout=60,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Groq news selection failed: {response.status_code} {response.text[:200]}")

    raw = str(response.json().get("choices", [{}])[0].get("message", {}).get("content", "") or "").strip()
    return _parse_news_selection(raw)


def _fallback_news_selection(query: str, results: list[dict]) -> NewsSelectionOutput:
    first = results[0] if results else {}
    title = str(first.get("title", "") or "").strip() or query
    content = str(first.get("content", "") or "").strip()
    return NewsSelectionOutput(
        topic=title,
        summary=content or f"Current news topic selected from query: {query}",
        image_query=title,
        source_titles=[title] if title else [],
        rationale="Selected the highest-ranked current news result.",
    )


def _tavily_latest_news(query: str, country: str) -> tuple[str, list[dict]]:
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    payload = client.search(
        query=query,
        search_depth="advanced",
        topic="news",
        time_range="day",
        days=1,
        max_results=max(1, settings.latest_news_max_results),
        include_answer=True,
        include_images=True,
        country=country or None,
    )
    results = [_compact_news_result(item) for item in (payload.get("results", []) or []) if isinstance(item, dict)]
    return str(payload.get("answer", "") or ""), results


def _groq_latest_news(query: str) -> tuple[NewsSelectionOutput, list[dict]]:
    from prompts import get_groq_latest_news_prompt
    today = date.today().isoformat()
    prompt = get_groq_latest_news_prompt(today_date=today, query=query)
    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {settings.groq_api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": settings.groq_research_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_completion_tokens": 1200,
        },
        timeout=75,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Groq latest news search failed: {response.status_code} {response.text[:200]}")

    payload = response.json()
    message = payload.get("choices", [{}])[0].get("message", {})
    selection = _parse_news_selection(str(message.get("content", "") or "").strip())
    search_results: list[dict] = []
    for tool in message.get("executed_tools", []) or []:
        raw_results = tool.get("search_results", [])
        if isinstance(raw_results, dict):
            raw_results = raw_results.get("results", [])
        if isinstance(raw_results, list):
            search_results.extend(_compact_news_result(item) for item in raw_results if isinstance(item, dict))
    return selection, search_results


def news_topic_node(state: ReelState) -> ReelState:
    """When requested, discover today's news and choose exactly one topic."""
    if state.get("input_mode") in {"script", "audio"} or not state.get("latest_news"):
        return {**state, "current_step": "news_skipped"}

    query = (state.get("news_query") or settings.latest_news_query).strip() or settings.latest_news_query
    country = (state.get("news_country") or settings.latest_news_country).strip()
    console.print("[bold cyan]🗞️  Finding today's latest news topic...[/bold cyan]")

    errors: list[str] = []
    if os.getenv("TAVILY_API_KEY"):
        try:
            answer, results = _tavily_latest_news(query, country)
            if not results:
                raise RuntimeError("Tavily returned no news results")

            if settings.groq_api_key:
                try:
                    selection = _select_news_with_groq(query, results)
                except Exception as e:
                    errors.append(f"news selection: {e}")
                    selection = _fallback_news_selection(query, results)
            else:
                selection = _fallback_news_selection(query, results)

            selected_topic = selection.topic.strip()
            news_summary = (
                f"Latest-news discovery query: {query}\n"
                f"Selected topic: {selected_topic}\n"
                f"Editor summary: {selection.summary}\n"
                f"Discovery answer: {answer}"
            ).strip()
            console.print(f"[green]✓ Selected news topic: {selected_topic}[/green]")
            return {
                **state,
                "topic": selected_topic,
                "style": "news",
                "image_search_query": state.get("image_search_query") or selection.image_query,
                "selected_news_topic": selected_topic,
                "news_sources": results,
                "research_summary": news_summary,
                "current_step": "news_done",
                "errors": errors,
            }
        except Exception as e:
            errors.append(f"Tavily latest news: {e}")
            console.print(f"[yellow]⚠ Tavily latest-news search failed ({e}), trying fallback[/yellow]")

    if settings.groq_api_key:
        try:
            selection, results = _groq_latest_news(query)
            selected_topic = selection.topic.strip()
            console.print(f"[green]✓ Selected news topic: {selected_topic}[/green]")
            return {
                **state,
                "topic": selected_topic,
                "style": "news",
                "image_search_query": state.get("image_search_query") or selection.image_query,
                "selected_news_topic": selected_topic,
                "news_sources": results,
                "research_summary": f"Selected topic: {selected_topic}\nEditor summary: {selection.summary}",
                "current_step": "news_done",
                "errors": errors,
            }
        except Exception as e:
            errors.append(f"Groq latest news: {e}")
            console.print(f"[yellow]⚠ Groq latest-news search failed ({e})[/yellow]")

    console.print("[yellow]⚠ Latest-news discovery unavailable, continuing with provided topic[/yellow]")
    fallback_topic = state.get("topic") or query
    return {
        **state,
        "topic": fallback_topic,
        "style": "news",
        "selected_news_topic": fallback_topic,
        "research_summary": f"Topic: {fallback_topic}",
        "current_step": "news_failed",
        "errors": errors or ["latest news: no configured provider succeeded"],
    }


# ─────────────────────────────────────────────────────────────
# 1. RESEARCH NODE  (Groq Compound with Tavily fallback)
# ─────────────────────────────────────────────────────────────

def _build_research_summary(topic: str, answer: str, results: list[dict]) -> str:
    """Build a compact context block for the reel script writer."""
    summary_parts = [f"Topic: {topic}"]
    if answer:
        summary_parts.append(f"Internet research: {answer}")

    for i, result in enumerate(results[:3], 1):
        title = result.get("title", "")
        content = result.get("content", "")[:300]
        url = result.get("url", "")
        summary_parts.append(f"[{i}] {title}: {content} {url}".strip())

    return "\n".join(summary_parts)


def _groq_research(topic: str) -> tuple[str, list[dict]]:
    """Ask Groq Compound to research the topic using its built-in web search."""
    from prompts import get_groq_research_prompt
    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {settings.groq_api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": settings.groq_research_model,
            "messages": [
                {
                    "role": "user",
                    "content": get_groq_research_prompt(topic),
                }
            ],
            "max_completion_tokens": 800,
        },
        timeout=60,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Groq research failed: {response.status_code} {response.text[:200]}")

    payload = response.json()
    message = payload.get("choices", [{}])[0].get("message", {})
    answer = str(message.get("content", "") or "").strip()
    search_results: list[dict] = []
    for tool in message.get("executed_tools", []) or []:
        raw_results = tool.get("search_results", [])
        if isinstance(raw_results, dict):
            raw_results = raw_results.get("results", [])
        if isinstance(raw_results, list):
            search_results.extend(item for item in raw_results if isinstance(item, dict))
    return answer, search_results


def _tavily_research(topic: str) -> tuple[str, list[dict]]:
    """Search Tavily when Groq Compound is unavailable."""
    from tavily import TavilyClient
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    payload = client.search(
        query=topic,
        search_depth="advanced",
        max_results=5,
        include_answer=True,
    )
    return str(payload.get("answer", "") or ""), payload.get("results", []) or []


def research_node(state: ReelState) -> ReelState:
    """Search the internet for current facts, with a Groq Compound fallback."""
    input_mode = state.get("input_mode", "topic")
    if input_mode in {"script", "audio"}:
        label = "uploaded audio" if input_mode == "audio" else "provided script"
        console.print(f"[cyan]Skipping research for {label} mode[/cyan]")
        return {
            **state,
            "research_results": [],
            "research_summary": f"Using {label}; no topic research requested.",
            "current_step": "research_skipped",
        }

    providers = []
    if os.getenv("TAVILY_API_KEY"):
        providers.append(("Tavily", _tavily_research))
    if settings.groq_api_key:
        providers.append(("Groq Compound", _groq_research))

    for provider_name, research in providers:
        console.print(f"[bold cyan]🔍 Researching topic with {provider_name}...[/bold cyan]")
        try:
            answer, search_results = research(state["topic"])
            summary = _build_research_summary(state["topic"], answer, search_results)
            news_context = _news_context_block(state)
            if news_context:
                summary = f"{news_context}\n\n{summary}"
            console.print(f"[green]✓ Internet research ready via {provider_name}[/green]")
            return {
                **state,
                "research_results": search_results,
                "research_summary": summary,
                "current_step": "research_done",
            }
        except Exception as e:
            console.print(f"[yellow]⚠ {provider_name} unavailable ({e}), trying fallback[/yellow]")

    console.print("[yellow]⚠ Internet research unavailable, proceeding with the topic only[/yellow]")
    fallback_summary = f"Topic: {state['topic']}"
    news_context = _news_context_block(state)
    if news_context:
        fallback_summary = f"{news_context}\n\n{fallback_summary}"
    return {
        **state,
        "research_results": [],
        "research_summary": fallback_summary,
        "current_step": "research_done",
        "errors": ["research: no configured internet research provider succeeded"],
    }


# ─────────────────────────────────────────────────────────────
# 2. SCRIPT NODE  (Provided script or Groq)
# ─────────────────────────────────────────────────────────────

def _split_provided_script(text: str, max_chars: int = 150) -> list[str]:
    """Split user-provided narration into compact, readable chunks."""
    clean = re.sub(r"\s+", " ", text or "").strip()
    if not clean:
        return []

    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?।])\s+", clean)
        if part.strip()
    ]
    if not sentences:
        sentences = [clean]

    chunks: list[str] = []
    for sentence in sentences:
        if len(sentence) <= max_chars:
            chunks.append(sentence)
            continue
        chunks.extend(textwrap.wrap(
            sentence,
            width=max_chars,
            break_long_words=False,
            break_on_hyphens=False,
        ))
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def _screen_text_from_chunk(chunk: str, max_words: int = 8) -> str:
    words = re.sub(r"\s+", " ", chunk or "").strip().split()
    return " ".join(words[:max_words]) if words else ""


def _provided_script_segments(script_text: str) -> list[dict]:
    animations = ["fade_in", "slide_up", "zoom_in", "pop", "typewriter", "scale_bounce"]
    chunks = _split_provided_script(script_text)
    segments = []
    for idx, chunk in enumerate(chunks):
        word_count = max(1, len(chunk.split()))
        segments.append({
            "text": _screen_text_from_chunk(chunk),
            "voiceover": chunk,
            "duration": max(2.0, min(6.0, word_count / 2.5)),
            "animation": animations[idx % len(animations)],
            "delay_before": 0.0,
        })
    return segments


def _provided_script_state(state: ReelState, script_text: str) -> ReelState:
    segments = _provided_script_segments(script_text)
    subtitles = _segments_to_subtitles(segments)
    chunks = _split_provided_script(script_text)
    hook = chunks[0] if chunks else ""
    body = " ".join(chunks[1:]).strip() if len(chunks) > 1 else script_text.strip()
    image_query = _resolve_image_query(state)

    return {
        **state,
        "hook": hook,
        "script": body,
        "segments": segments,
        "subtitles": subtitles,
        "caption": "",
        "hashtags": [],
        "cta": "",
        "video_query": image_query,
        "motion_style": state.get("motion_style") or "smooth_parallax",
        "background_style": state.get("background_style") or "minimal_mesh",
        "current_step": "script_provided",
    }

def script_node(state: ReelState) -> ReelState:
    """Use Groq to generate hook, script, structured segments with timing + animations."""
    input_mode = state.get("input_mode", "topic")
    if input_mode == "audio":
        console.print("[cyan]Skipping script generation for uploaded audio mode[/cyan]")
        return {
            **state,
            "hook": "",
            "script": "",
            "segments": [],
            "subtitles": [],
            "caption": "",
            "hashtags": [],
            "cta": "",
            "video_query": _resolve_image_query(state),
            "motion_style": state.get("motion_style") or "cinematic_drift",
            "background_style": state.get("background_style") or "minimal_mesh",
            "current_step": "script_audio_only",
        }

    source_script = str(state.get("source_script") or "").strip()
    if input_mode == "script" and source_script:
        console.print("[cyan]Using provided script without AI rewriting[/cyan]")
        return _provided_script_state(state, source_script)

    console.print("[bold cyan]✍️  Generating script with Groq...[/bold cyan]")

    style_instructions = {
        "educational": "Teach clearly, use simple language, add surprising facts.",
        "viral":       "Make it shocking, emotional, create FOMO, be bold.",
        "storytelling": "Tell a mini story with tension and resolution.",
        "cinematic":    "Make it feel like a movie trailer. Dramatic pauses, evocative words.",
        "news":         "Report it like a breaking news segment. Fast-paced, factual, urgent.",
        "comedy":       "Make it funny, lighthearted, and engaging. Use humor and wit.",
        "motivational": "Inspire the viewer. Use strong, empowering, and uplifting language.",
        "history":      "Explain the topic as a chronological, respectful, fact-driven historical mini documentary.",
        "auto":         "Analyze the topic and choose the absolute best style (e.g. viral, educational).",
    }
    style_hint = style_instructions.get(state.get("style", "auto"), style_instructions["auto"])
    duration = state.get('duration', 30)
    language = state.get("language", "English")
    language_rules = ""
    if _is_bangla_language(state):
        language_rules = """
BANGLA OUTPUT RULES:
- Write the hook, script, segment text, voiceover, caption, CTA, and hashtags in Bangla/Bengali script.
- If the topic is historical, use a short documentary flow: curiosity hook, timeline, conflict, turning point, result, closing.
- Keep dates, names, and places factual. Do not invent exact dates or casualty numbers when research context does not support them.
- Use natural Bengali narration with clear pauses and short sentences that sound good in TTS.
- Keep the image/video search query concise and directly related to the historical subject.
"""

    prompt = f"""
You are an expert short-form video scriptwriter AND motion-graphics director for Instagram Reels and TikTok.

RESEARCH CONTEXT:
{state.get("research_summary", f"Topic: {state['topic']}")}

TASK: Create a {duration}-second reel with PRECISE scene-by-scene timing.
Style: {state.get('style', 'viral')} — {style_hint}
Language: {language}
{language_rules}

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
- Return only a valid JSON object with every field from the requested schema.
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

REQUIRED JSON SCHEMA:
{json.dumps(ScriptOutput.model_json_schema(), ensure_ascii=False)}
"""

    headers = {
        "Authorization": f"Bearer {settings.groq_api_key}",
        "Content-Type": "application/json",
    }
    messages = [{"role": "user", "content": prompt}]
    data = None
    validation_error = None

    for attempt in range(2):
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json={
                "model": settings.groq_script_model,
                "messages": messages,
                "response_format": {"type": "json_object"},
                "temperature": 0.7 if attempt == 0 else 0.2,
                "max_completion_tokens": 4096,
            },
            timeout=90,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Groq script generation failed: {response.status_code} {response.text[:300]}")
        payload = response.json()
        raw = str(payload.get("choices", [{}])[0].get("message", {}).get("content", "") or "").strip()

        try:
            data = ScriptOutput.model_validate_json(raw).model_dump()
            break
        except Exception as e:
            validation_error = e
            messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        "Your JSON did not match the required schema. Return a corrected JSON object only. "
                        f"Validation error: {e}"
                    ),
                },
            ]

    if data is None:
        raise RuntimeError(f"Groq returned an invalid script payload: {validation_error}")

    # Extract segments and validate/fix them
    segments = data.get("segments", [])
    segments = _validate_segments(segments, duration)

    # Build legacy subtitles from segments for SRT compatibility
    subtitles = _segments_to_subtitles(segments)

    chosen_style = str(data.get("suggested_style", state.get("style", "viral")) or "viral").lower().strip()
    style_aliases = {
        "historical": "history",
        "documentary": "history",
    }
    chosen_style = style_aliases.get(chosen_style, chosen_style)
    if chosen_style not in VALID_STYLES:
        chosen_style = state.get("style", "auto")
    hashtags = []
    for tag in data.get("hashtags", []) or []:
        clean_tag = str(tag).strip().lstrip("#").replace(" ", "_")
        if clean_tag:
            hashtags.append(clean_tag)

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
        "hashtags": hashtags,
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
# 3. TTS NODE  (Edge Bangla TTS, Groq Orpheus, Gemini fallback)
# ─────────────────────────────────────────────────────────────

def _supports_groq_tts(state: ReelState) -> bool:
    language = str(state.get("language", "english") or "english").lower().strip()
    return bool(settings.groq_api_key and language in {"english", "en", "arabic", "ar"})


def _supports_edge_tts(state: ReelState) -> bool:
    enabled = os.getenv("EDGE_TTS_ENABLED", "true").lower().strip() in {"1", "true", "yes", "on"}
    return enabled and _is_bangla_language(state)


def _keep_intermediate_audio() -> bool:
    return os.getenv("REEL_KEEP_INTERMEDIATE_AUDIO", "false").lower().strip() in {"1", "true", "yes", "on"}


def _keep_intermediate_video() -> bool:
    return os.getenv("REEL_KEEP_INTERMEDIATE_VIDEO", "false").lower().strip() in {"1", "true", "yes", "on"}


def _cleanup_embedded_voice_audio(path: str | None) -> str | None:
    """Delete the temporary narration file after it has been embedded in the MP4."""
    if not path or _keep_intermediate_audio():
        return path
    try:
        Path(path).unlink(missing_ok=True)
        console.print("[dim]Temporary narration audio embedded into reel and cleaned up[/dim]")
    except OSError as exc:
        console.print(f"[yellow]⚠ Could not remove temporary narration audio: {exc}[/yellow]")
        return path
    return None


def _cleanup_intermediate_background(path: str | None, output_dir: Path) -> str | None:
    """Delete generated background videos so users do not open silent intermediates."""
    if not path or _keep_intermediate_video():
        return path
    try:
        bg_path = Path(path).resolve()
        out_path = output_dir.resolve()
    except OSError:
        return path
    allowed_names = {"background.mp4", "background_images.mp4"}
    if bg_path.parent != out_path or bg_path.name not in allowed_names:
        return path
    try:
        bg_path.unlink(missing_ok=True)
        console.print("[dim]Temporary silent background video cleaned up[/dim]")
    except OSError as exc:
        console.print(f"[yellow]⚠ Could not remove temporary background video: {exc}[/yellow]")
        return path
    return None


def _run_async_blocking(coro):
    """Run an async coroutine from sync code, even if a loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: dict[str, object] = {}

    def runner():
        try:
            result["value"] = asyncio.run(coro)
        except BaseException as exc:
            result["error"] = exc

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")


def _edge_tts_wav(text: str, state: ReelState) -> bytes:
    """Generate a WAV narration clip with Microsoft Edge TTS."""
    try:
        import edge_tts
    except ImportError as exc:
        raise RuntimeError("edge-tts is not installed. Run: uv sync") from exc

    ffmpeg_bin = _resolve_ffmpeg_executable()
    if not ffmpeg_bin:
        raise RuntimeError("FFmpeg is required to convert Edge TTS audio")

    wav_chunks: list[bytes] = []
    chunks = _split_tts_text(text, max_chars=650)
    if not chunks:
        raise RuntimeError("No text provided for Edge TTS")

    for chunk in chunks:
        with tempfile.TemporaryDirectory() as tmp_dir:
            mp3_path = Path(tmp_dir) / "edge_tts.mp3"
            wav_path = Path(tmp_dir) / "edge_tts.wav"

            async def save_mp3():
                communicate = edge_tts.Communicate(
                    chunk,
                    settings.edge_tts_voice,
                    rate=settings.edge_tts_rate,
                    volume=settings.edge_tts_volume,
                )
                await communicate.save(str(mp3_path))

            _run_async_blocking(save_mp3())
            if not mp3_path.exists() or mp3_path.stat().st_size == 0:
                raise RuntimeError("Edge TTS returned empty audio")

            result = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(mp3_path),
                    "-ac",
                    "1",
                    "-ar",
                    str(settings.gemini_tts_sample_rate),
                    str(wav_path),
                ],
                capture_output=True,
                timeout=120,
            )
            if result.returncode != 0:
                stderr = (result.stderr or result.stdout or b"").decode("utf-8", errors="ignore")
                raise RuntimeError(f"Edge TTS conversion failed: {stderr[-300:]}")
            if not wav_path.exists() or wav_path.stat().st_size <= 44:
                raise RuntimeError("Edge TTS conversion returned empty WAV audio")
            wav_chunks.append(wav_path.read_bytes())

    return _combine_wav_chunks(wav_chunks)


def _split_tts_text(text: str, max_chars: int = 200) -> list[str]:
    """Split narration into Groq Orpheus-compatible chunks."""
    clean = re.sub(r"\s+", " ", text or "").strip()
    if not clean:
        return []
    return textwrap.wrap(
        clean,
        width=max_chars,
        break_long_words=True,
        break_on_hyphens=False,
    )


def _combine_wav_chunks(wav_chunks: list[bytes]) -> bytes:
    """Join compatible WAV responses without introducing audio gaps."""
    if not wav_chunks:
        raise RuntimeError("TTS returned no audio")
    if len(wav_chunks) == 1:
        return wav_chunks[0]

    combined_frames = bytearray()
    audio_format: tuple[int, int, int] | None = None
    for wav_bytes in wav_chunks:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
            current_format = (
                wav_file.getnchannels(),
                wav_file.getsampwidth(),
                wav_file.getframerate(),
            )
            if audio_format is None:
                audio_format = current_format
            elif current_format != audio_format:
                raise RuntimeError("TTS returned incompatible WAV chunks")
            combined_frames.extend(wav_file.readframes(wav_file.getnframes()))

    channels, sample_width, sample_rate = audio_format or (1, 2, 24000)
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(combined_frames)
    return output.getvalue()


def _groq_tts_wav(text: str, state: ReelState) -> bytes:
    """Generate a WAV narration clip with Groq Orpheus."""
    language = str(state.get("language", "english") or "english").lower().strip()
    if language in {"arabic", "ar"}:
        model = os.getenv("GROQ_TTS_ARABIC_MODEL", "canopylabs/orpheus-arabic-saudi")
        voice = os.getenv("GROQ_TTS_ARABIC_VOICE", "noura")
    else:
        model = settings.groq_tts_model
        voice = settings.groq_tts_voice

    wav_chunks = []
    for chunk in _split_tts_text(text):
        response = requests.post(
            "https://api.groq.com/openai/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {settings.groq_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "voice": voice,
                "input": chunk,
                "response_format": "wav",
            },
            timeout=60,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Groq TTS failed: {response.status_code} {response.text[:200]}")
        wav_chunks.append(response.content)

    return _combine_wav_chunks(wav_chunks)


def _gemini_tts_wav(client, text: str) -> bytes:
    """Generate a WAV narration clip with Gemini TTS."""
    response = client.models.generate_content(
        model=settings.gemini_tts_model,
        contents=text,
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
    return _extract_wav_from_response(response)


def _windows_sapi_tts_wav(text: str) -> bytes:
    """Generate narration locally with Windows Speech Synthesis."""
    powershell = shutil.which("powershell") or shutil.which("powershell.exe")
    if os.name != "nt" or not powershell:
        raise RuntimeError("Local Windows TTS is unavailable")

    encoded_text = base64.b64encode(text.encode("utf-8")).decode("ascii")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)

    escaped_path = str(wav_path).replace("'", "''")
    script = (
        f"$text=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{encoded_text}'));"
        f"$path='{escaped_path}';"
        "Add-Type -AssemblyName System.Speech;"
        "$voice=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "$voice.Rate=[int]$env:WINDOWS_TTS_RATE;"
        "$voice.Volume=[int]$env:WINDOWS_TTS_VOLUME;"
        "$voice.SetOutputToWaveFile($path);"
        "$voice.Speak($text);"
        "$voice.Dispose();"
    )
    env = {
        **os.environ,
        "WINDOWS_TTS_RATE": os.getenv("WINDOWS_TTS_RATE", "0"),
        "WINDOWS_TTS_VOLUME": os.getenv("WINDOWS_TTS_VOLUME", "100"),
    }
    try:
        result = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            env=env,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Local Windows TTS failed: {(result.stderr or result.stdout)[-300:]}")
        audio_bytes = wav_path.read_bytes()
        if len(audio_bytes) <= 44:
            raise RuntimeError("Local Windows TTS returned empty audio")
        return audio_bytes
    finally:
        wav_path.unlink(missing_ok=True)


def _has_usable_audio(path: str | None) -> bool:
    """Check that an audio asset exists and contains more than a WAV header."""
    if not path:
        return False
    try:
        return Path(path).is_file() and Path(path).stat().st_size > 44
    except OSError:
        return False


def _resolve_ffprobe_executable() -> str | None:
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        return ffprobe

    ffmpeg = _resolve_ffmpeg_executable()
    if ffmpeg:
        candidate = Path(ffmpeg).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if candidate.exists():
            return str(candidate)
    return None


def _probe_audio_duration(path: str | None) -> float:
    """Return media duration in seconds, using ffprobe with a pydub fallback."""
    if not path:
        return 0.0

    ffprobe = _resolve_ffprobe_executable()
    if ffprobe:
        try:
            result = subprocess.run(
                [
                    ffprobe,
                    "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    path,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            if result.returncode == 0:
                return max(0.0, float((result.stdout or "").strip()))
        except Exception:
            pass

    try:
        from pydub import AudioSegment
        return max(0.0, len(AudioSegment.from_file(path)) / 1000.0)
    except Exception:
        return 0.0


def tts_node(state: ReelState) -> ReelState:
    """Convert the script to voice audio (WAV) and sync visual segments."""
    console.print("[bold cyan]🎙️  Converting script to voice...[/bold cyan]")

    source_audio_path = state.get("source_audio_path")
    if _has_usable_audio(source_audio_path):
        audio_duration = _probe_audio_duration(source_audio_path)
        duration = audio_duration or float(state.get("duration", 30) or 30)
        console.print(f"[green]✓ Using uploaded audio → {source_audio_path} ({duration:.2f}s)[/green]")
        return {
            **state,
            "audio_enabled": True,
            "duration": duration,
            "voice_audio_path": source_audio_path,
            "current_step": "tts_uploaded",
        }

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

    use_edge = _supports_edge_tts(state)
    use_groq = False if use_edge else _supports_groq_tts(state)
    use_gemini = True
    provider_name = "Edge TTS" if use_edge else ("Groq Orpheus" if use_groq else "Gemini TTS")
    if use_edge:
        console.print(f"[dim]Using Edge Bengali voice: {settings.edge_tts_voice}[/dim]")
    if settings.groq_api_key and not use_groq and not use_edge:
        console.print("[yellow]⚠ Groq TTS does not support this language, using Gemini TTS[/yellow]")
    client = None

    def synthesize(text: str) -> bytes:
        nonlocal use_edge, use_groq, use_gemini, provider_name, client
        if use_edge:
            try:
                return _edge_tts_wav(text, state)
            except Exception as e:
                use_edge = False
                use_groq = _supports_groq_tts(state)
                provider_name = "Groq Orpheus" if use_groq else "Gemini TTS"
                console.print(f"[yellow]⚠ Edge TTS unavailable ({e}), using {provider_name}[/yellow]")
        if use_groq:
            try:
                return _groq_tts_wav(text, state)
            except Exception as e:
                use_groq = False
                provider_name = "Gemini TTS"
                console.print(f"[yellow]⚠ Groq Orpheus unavailable ({e}), using Gemini TTS[/yellow]")
        if use_gemini:
            try:
                if client is None:
                    client = genai.Client(api_key=settings.google_api_key or os.getenv("GOOGLE_API_KEY"))
                return _gemini_tts_wav(client, text)
            except Exception as e:
                use_gemini = False
                provider_name = "Local Windows TTS"
                console.print(f"[yellow]⚠ Gemini TTS unavailable ({e}), using local Windows narration[/yellow]")
        provider_name = "Local Windows TTS"
        return _windows_sapi_tts_wav(text)

    segments = state.get("segments", [])
    if not segments:
        # Fallback if no segments are found
        full_script = f"{state['hook']}. {state['script']} {state['cta']}"
        try:
            audio_bytes = synthesize(full_script)
        except Exception as e:
            console.print(f"[red]✗ {provider_name} failed: {e}[/red]")
            return {**state, "errors": [f"tts: {str(e)}"], "current_step": "tts_failed"}

        with open(voice_path, "wb") as f:
            f.write(audio_bytes)

        audio_duration = _probe_audio_duration(voice_path) or float(state.get("duration", 30) or 30)
        console.print(f"[green]✓ Voice saved via {provider_name} → {voice_path}[/green]")
        return {**state, "duration": audio_duration, "voice_audio_path": voice_path, "current_step": "tts_done"}

    # Process segment by segment to perfectly sync audio duration with visual duration
    out_frames = bytearray()
    sample_rate = settings.gemini_tts_sample_rate
    channels = 1
    sampwidth = 2
    
    console.print(f"  [dim]Generating audio for {len(segments)} segments to ensure precision sync...[/dim]")

    updated_segments = []
    
    for i, seg in enumerate(segments):
        seg = dict(seg)
        # Prefer the voiceover field, fallback to on-screen text
        text_to_speak = seg.get("voiceover", "").strip() or seg.get("text", "").strip()
        if not text_to_speak:
            updated_segments.append(seg)
            continue
            
        try:
            if not use_groq and not use_edge:
                time.sleep(2)
            for retry in range(3):
                try:
                    wav_bytes = synthesize(text_to_speak)
                    break
                except Exception as e:
                    if "429" in str(e) and retry < 2:
                        retry_delay = 5 if (use_groq or use_edge) else 60
                        console.print(f"  [dim]Rate limit hit. Waiting {retry_delay}s before retry...[/dim]")
                        time.sleep(retry_delay)
                    else:
                        raise e
            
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
            
    if not out_frames:
        Path(voice_path).unlink(missing_ok=True)
        msg = "No narration audio could be generated"
        console.print(f"[red]✗ {msg}[/red]")
        return {
            **state,
            "voice_audio_path": None,
            "errors": [f"tts: {msg}"],
            "current_step": "tts_failed",
        }

    with wave.open(voice_path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(sample_rate)
        w.writeframes(out_frames)

    total_actual_duration = sum((float(seg.get("delay_before", 0.0)) + float(seg.get("duration", 0.0))) for seg in updated_segments)
    state_duration = _probe_audio_duration(voice_path) or total_actual_duration

    # Re-build subtitles based on correctly sync'd audio times
    subtitles = _segments_to_subtitles(updated_segments)

    console.print(f"[green]✓ Voice saved via {provider_name} & segments synced → {voice_path} ({total_actual_duration:.2f}s)[/green]")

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
    """Generate a background video: Google image slideshow or local motion graphics."""
    console.print("[bold cyan]🎬 Building background visuals...[/bold cyan]")

    output_dir = Path(os.getenv("OUTPUT_DIR", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = str(output_dir / "background.mp4")
    ffmpeg_bin = _resolve_ffmpeg_executable()

    image_source = _normalize_image_source(state)
    image_urls: list[str] = []
    image_paths: list[str] = []

    if image_source != "none":
        preferred_sources: list[str] = []
        if image_source == "auto":
            if _can_use_google_images():
                preferred_sources.append("google")
            if _can_use_tavily_images():
                preferred_sources.append("tavily")
        else:
            preferred_sources = [image_source]

        if image_source == "google" and not _can_use_google_images():
            console.print("[yellow]⚠ Google image search is not configured — skipping[/yellow]")
        if image_source == "tavily" and not _can_use_tavily_images():
            console.print("[yellow]⚠ Tavily image search is not configured — skipping[/yellow]")

        for source in preferred_sources:
            try:
                query = _resolve_image_query(state)
                shot_seconds = max(0.1, float(os.getenv("REEL_IMAGE_SECONDS", "5")))
                shot_count = max(1, math.ceil(float(state.get("duration", 30) or 30) / shot_seconds))
                max_images = max(shot_count, int(os.getenv("REEL_IMAGE_COUNT", str(settings.google_cse_num or 8))))
                if source == "google":
                    image_urls = _google_image_search(query, max_results=max_images)
                else:
                    image_urls = _tavily_image_search(query, max_results=max_images)

                image_paths = _download_images(image_urls, output_dir, max_images)
                if image_paths and ffmpeg_bin:
                    slideshow_path = str(output_dir / "background_images.mp4")
                    create_image_slideshow_video(
                        image_paths=image_paths,
                        output_path=slideshow_path,
                        duration=float(state.get("duration", 30) or 30),
                        ffmpeg_bin=ffmpeg_bin,
                    )
                    console.print(f"[green]✓ Image slideshow saved → {slideshow_path}[/green]")
                    return {
                        **state,
                        "background_video_path": slideshow_path,
                        "image_source": source,
                        "generated_image_query": query,
                        "image_urls": image_urls,
                        "image_paths": image_paths,
                        "current_step": "video_done",
                    }

                if image_urls:
                    console.print("[yellow]⚠ Image downloads failed — trying fallback source[/yellow]")
                else:
                    console.print("[yellow]⚠ No images found — trying fallback source[/yellow]")
            except Exception as e:
                console.print(f"[yellow]⚠ {source} image search failed ({e}) — trying fallback[/yellow]")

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
        "image_source": image_source,
        "generated_image_query": _resolve_image_query(state),
        "image_urls": image_urls,
        "image_paths": image_paths,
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
    Merge background video + voiceover + optional music
    into a final vertical reel (1080x1920, 9:16).

    Segment text overlays are disabled by default for a clean, narration-first reel.
    Image slideshows already contain eased photo motion, so they are not moved
    a second time during final composition.
    """
    console.print("[bold cyan]🎬 Compositing reel with FFmpeg...[/bold cyan]")

    output_dir = Path(os.getenv("OUTPUT_DIR", "./output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    topic_slug = slugify(str(state.get("topic", "reel")))
    output_path = str(output_dir / f"reel_{topic_slug}.mp4")

    bg_video    = state.get("background_video_path", "")
    voice_audio = state.get("voice_audio_path", "")
    music_path  = state.get("music_path", "")
    duration    = float(state.get("duration", 30) or 30)
    segments    = state.get("segments", [])

    width  = int(os.getenv("REEL_WIDTH", 1080))
    height = int(os.getenv("REEL_HEIGHT", 1920))
    fps    = int(os.getenv("REEL_FPS", 30))
    ffmpeg_bin = _resolve_ffmpeg_executable()
    motion_style = _pick_motion_style(state)

    # ── Build FFmpeg filter graph ─────────────────────────────
    seed_text = f"{state.get('topic', '')}|{state.get('style', '')}|{motion_style}"
    motion_seed = int(hashlib.md5(seed_text.encode("utf-8")).hexdigest()[:8], 16)

    if state.get("image_paths"):
        vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1"
    else:
        vf = _build_background_motion_filter(width, height, motion_style, motion_seed)

    # ── Optional per-segment animated text overlays ───────────
    if _text_overlays_enabled():
        segment_filters = _build_segment_drawtext_filters(segments, state)
        if segment_filters:
            vf += segment_filters
            console.print(f"[green]✓ Added {len(segments)} animated text segments[/green]")
    else:
        console.print("[dim]Text overlays disabled[/dim]")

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

    has_voice = _has_usable_audio(voice_audio)
    has_music = _has_usable_audio(music_path)
    if state.get("audio_enabled", True) and not has_voice:
        msg = "Narration was requested but no usable voice audio was generated"
        console.print(f"[red]✗ {msg}[/red]")
        return {
            **state,
            "errors": state.get("errors", []) + [f"ffmpeg: {msg}"],
            "current_step": "ffmpeg_failed",
        }

    # Inputs
    cmd += ["-stream_loop", "-1", "-i", bg_video]   # loop background
    if has_voice:
        cmd += ["-i", voice_audio]
    if has_music:
        cmd += ["-i", music_path]

    # Video filter
    cmd += ["-vf", vf]

    # Audio mixing
    audio_sample_rate = os.getenv("REEL_AUDIO_SAMPLE_RATE", "48000")
    audio_channels = os.getenv("REEL_AUDIO_CHANNELS", "2")
    voice_volume = os.getenv("REEL_VOICE_VOLUME", "2.0")
    loudnorm_i = os.getenv("REEL_AUDIO_LOUDNORM_I", "-16")
    audio_finish_filter = (
        f"loudnorm=I={loudnorm_i}:TP=-1.5:LRA=11,"
        f"aresample={audio_sample_rate},"
        f"aformat=sample_rates={audio_sample_rate}:channel_layouts=stereo"
    )

    if has_voice and has_music:
        cmd += [
            "-filter_complex",
            (
                f"[1:a]volume={voice_volume}[voice];"
                "[2:a]volume=0.15[music];"
                "[voice][music]amix=inputs=2:duration=first,"
                f"{audio_finish_filter}[aout]"
            ),
            "-map", "0:v", "-map", "[aout]",
        ]
    elif has_voice:
        cmd += ["-map", "0:v", "-map", "1:a", "-af", f"volume={voice_volume},{audio_finish_filter}"]
    else:
        cmd += ["-an"]

    # Output settings
    if has_voice:
        cmd += ["-shortest"]
    else:
        cmd += ["-t", f"{duration:.3f}"]

    cmd += [
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-c:a", "aac",
        "-b:a", "128k",
        "-ar", audio_sample_rate,
        "-ac", audio_channels,
        "-r", str(fps),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        output_path,
    ]

    console.print(f"[dim]Motion style: {motion_style}[/dim]")
    console.print(f"[dim]Running: {' '.join(cmd[:8])}...[/dim]")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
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
    voice_audio_path = _cleanup_embedded_voice_audio(voice_audio if has_voice else None)
    background_video_path = _cleanup_intermediate_background(bg_video, output_dir)

    return {
        **state,
        "motion_style": motion_style,
        "render_pipeline": "ffmpeg",
        "output_path": output_path,
        "background_video_path": background_video_path,
        "voice_audio_path": voice_audio_path,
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
        .replace("'", "\u2019")
        .replace("\\", r"\\")
        .replace(":", r"\:")
        .replace("%", r"\%")
    )


def _escape_fontfile(path: str) -> str:
    return path.replace("\\", "/").replace(":", "\\:")


def _resolve_fontfile() -> str:
    fontfile = os.getenv("REEL_FONT_FILE", "").strip()
    if fontfile:
        return fontfile
    if os.name == "nt":
        win_dir = os.environ.get("WINDIR", "C:\\Windows")
        candidate = os.path.join(win_dir, "Fonts", "arial.ttf")
        if Path(candidate).exists():
            return candidate
    return ""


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
    fontfile = _resolve_fontfile()
    font_arg = f":fontfile='{_escape_fontfile(fontfile)}'" if fontfile else f":font='{font}'"

    # Get animation expressions
    alpha_expr, x_expr, y_expr = _get_pro_animation_expressions(
        animation, start, end, fade_in, fade_out, y_pos
    )

    # Layer 1: Background box (if enabled)
    if style.get("box") and TextStyle.BOX_ENABLED:
        layers += (
            f",drawtext=text='{text}'"
            f"{font_arg}"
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
                f"{font_arg}"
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
        f"{font_arg}"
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
        f"{font_arg}"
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
