"""
api.py — FastAPI Backend for AI Reel Generator

Endpoints:
  POST /generate          → Start a reel generation job
  GET  /status/{job_id}   → Poll job status
  GET  /download/{job_id} → Download finished reel
  GET  /jobs              → List all jobs
  GET  /health            → Health check
"""

import os
import uuid
import asyncio
import threading
import importlib.util
from pathlib import Path
from typing import Optional
from datetime import datetime, timezone, timedelta

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv

load_dotenv()

from graph import reel_graph
from state import ReelState, create_initial_state, VALID_RENDERERS, VALID_STYLES, VALID_IMAGE_SOURCES
from nodes import _resolve_ffmpeg_executable

app = FastAPI(
    title="AI Reel Generator",
    description="Generate short-form reels using Groq, Gemini, LangGraph, image search, and FFmpeg",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job store (use Redis for production)
jobs: dict = {}
jobs_lock = threading.Lock()

# Job retention period (jobs older than this will be cleaned up)
JOB_RETENTION_HOURS = int(os.getenv("JOB_RETENTION_HOURS", "24"))


# ─────────────────────────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────────────────────────

class ReelRequest(BaseModel):
    topic: str = Field(..., example="How AI is replacing jobs in 2025")
    style: str = Field("viral", example="viral")          # viral | educational | storytelling | history
    duration: int = Field(30, ge=15, le=60, example=30)   # seconds
    language: str = Field("english", example="english")
    renderer: str = Field(os.getenv("REEL_RENDERER", "auto"), example="auto")
    audio_enabled: bool = Field(True, example=True)
    image_source: str = Field(os.getenv("REEL_IMAGE_SOURCE", "auto"), example="auto")
    image_query: str = Field("", example="")
    latest_news: bool = Field(False, example=False)
    news_query: str = Field(os.getenv("LATEST_NEWS_QUERY", ""), example="top latest breaking news today")
    news_country: str = Field(os.getenv("LATEST_NEWS_COUNTRY", ""), example="")

    @field_validator("style")
    @classmethod
    def validate_style(cls, v: str) -> str:
        normalized = v.lower().strip()
        if normalized not in VALID_STYLES:
            raise ValueError(f"style must be one of: {', '.join(VALID_STYLES)}")
        return normalized

    @field_validator("renderer")
    @classmethod
    def validate_renderer(cls, v: str) -> str:
        normalized = v.lower().strip()
        if normalized not in VALID_RENDERERS:
            raise ValueError(f"renderer must be one of: {', '.join(VALID_RENDERERS)}")
        return normalized

    @field_validator("image_source")
    @classmethod
    def validate_image_source(cls, v: str) -> str:
        normalized = v.lower().strip()
        if normalized not in VALID_IMAGE_SOURCES:
            raise ValueError(f"image_source must be one of: {', '.join(VALID_IMAGE_SOURCES)}")
        return normalized

class JobStatus(BaseModel):
    job_id: str
    status: str          # pending | running | done | failed
    current_step: str
    created_at: str
    output_path: Optional[str] = None
    thumbnail_path: Optional[str] = None
    motion_graphics_path: Optional[str] = None
    script_preview: Optional[str] = None
    motion_style: Optional[str] = None
    render_pipeline: Optional[str] = None
    audio_enabled: Optional[bool] = None
    image_source: Optional[str] = None
    image_urls: Optional[list] = None
    image_paths: Optional[list] = None
    selected_news_topic: Optional[str] = None
    news_sources: Optional[list] = None
    caption: Optional[str] = None
    hashtags: Optional[list] = None
    errors: Optional[list] = None


# ─────────────────────────────────────────────────────────────
# Background Job Runner
# ─────────────────────────────────────────────────────────────

async def run_pipeline(job_id: str, request: ReelRequest):
    """Run the LangGraph pipeline in the background."""
    with jobs_lock:
        jobs[job_id]["status"] = "running"

    initial_state = create_initial_state(
        topic=request.topic,
        style=request.style,
        duration=request.duration,
        language=request.language,
        renderer=request.renderer,
        audio_enabled=request.audio_enabled,
        image_source=request.image_source,
        image_query=request.image_query,
        latest_news=request.latest_news,
        news_query=request.news_query,
        news_country=request.news_country,
    )

    try:
        # Run LangGraph pipeline
        loop = asyncio.get_event_loop()
        final_state = await loop.run_in_executor(
            None,
            lambda: reel_graph.invoke(initial_state)
        )

        with jobs_lock:
            jobs[job_id].update({
                "status": "done" if final_state.get("completed") else "failed",
                "current_step": final_state.get("current_step", "unknown"),
                "output_path": final_state.get("output_path"),
                "thumbnail_path": final_state.get("thumbnail_path"),
                "motion_graphics_path": final_state.get("motion_graphics_path"),
                "voice_audio_path": final_state.get("voice_audio_path"),
                "script_preview": final_state.get("hook", "") + " " + final_state.get("script", "")[:150],
                "motion_style": final_state.get("motion_style"),
                "render_pipeline": final_state.get("render_pipeline"),
                "audio_enabled": final_state.get("audio_enabled", True),
                "image_source": final_state.get("image_source"),
                "image_urls": final_state.get("image_urls", []),
                "image_paths": final_state.get("image_paths", []),
                "selected_news_topic": final_state.get("selected_news_topic"),
                "news_sources": final_state.get("news_sources", []),
                "caption": final_state.get("caption"),
                "hashtags": final_state.get("hashtags"),
                "errors": final_state.get("errors", []),
                "final_state": final_state,
            })

    except Exception as e:
        with jobs_lock:
            jobs[job_id].update({
                "status": "failed",
                "current_step": "error",
                "errors": [str(e)],
            })


# ─────────────────────────────────────────────────────────────
# API Routes
# ─────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    ffmpeg_path = _resolve_ffmpeg_executable()
    return {
        "status": "ok",
        "gemini_key": bool(os.getenv("GOOGLE_API_KEY")),
        "groq_key": bool(os.getenv("GROQ_API_KEY")),
        "tavily_key": bool(os.getenv("TAVILY_API_KEY")),
        "ffmpeg_available": bool(ffmpeg_path),
        "moviepy_available": importlib.util.find_spec("moviepy") is not None,
        "edge_tts_available": importlib.util.find_spec("edge_tts") is not None,
        "edge_tts_voice": os.getenv("EDGE_TTS_VOICE", "bn-BD-PradeepNeural"),
        "default_renderer": os.getenv("REEL_RENDERER", "auto"),
        "latest_news_query": os.getenv("LATEST_NEWS_QUERY", ""),
    }


@app.post("/generate", response_model=JobStatus)
async def generate_reel(request: ReelRequest, background_tasks: BackgroundTasks):
    """Start an async reel generation job."""
    job_id = str(uuid.uuid4())[:8]

    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "status": "pending",
            "current_step": "queued",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "topic": request.topic,
            "output_path": None,
            "thumbnail_path": None,
            "motion_graphics_path": None,
            "voice_audio_path": None,
            "render_pipeline": request.renderer,
            "audio_enabled": request.audio_enabled,
            "image_source": request.image_source,
            "image_urls": [],
            "image_paths": [],
            "latest_news": request.latest_news,
            "selected_news_topic": None,
            "news_sources": [],
            "errors": [],
        }

    background_tasks.add_task(run_pipeline, job_id, request)

    return JobStatus(**jobs[job_id])


@app.get("/status/{job_id}", response_model=JobStatus)
async def get_status(job_id: str):
    """Poll the status of a generation job."""
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Job not found")

        job = jobs[job_id]
        return JobStatus(
            job_id=job["job_id"],
            status=job["status"],
            current_step=job["current_step"],
            created_at=job["created_at"],
            output_path=job.get("output_path"),
            thumbnail_path=job.get("thumbnail_path"),
            motion_graphics_path=job.get("motion_graphics_path"),
            script_preview=job.get("script_preview"),
            motion_style=job.get("motion_style"),
            render_pipeline=job.get("render_pipeline"),
            audio_enabled=job.get("audio_enabled"),
            image_source=job.get("image_source"),
            image_urls=job.get("image_urls"),
            image_paths=job.get("image_paths"),
            selected_news_topic=job.get("selected_news_topic"),
            news_sources=job.get("news_sources"),
            caption=job.get("caption"),
            hashtags=job.get("hashtags"),
            errors=job.get("errors"),
        )


@app.get("/download/{job_id}")
async def download_reel(job_id: str):
    """Download the finished reel MP4."""
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Job not found")

        job = jobs[job_id]
        if job["status"] != "done":
            raise HTTPException(status_code=400, detail=f"Job status: {job['status']}")

        output_path = job.get("output_path")

    if not output_path or not Path(output_path).exists():
        raise HTTPException(status_code=404, detail="Output file not found")

    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename=f"reel_{job_id}.mp4",
    )


@app.get("/script/{job_id}")
async def get_script(job_id: str):
    """Get full script, caption, hashtags for a job."""
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Job not found")

        job = jobs[job_id]
        final = job.get("final_state", {})

        return {
            "hook": final.get("hook"),
            "script": final.get("script"),
            "cta": final.get("cta"),
            "motion_style": final.get("motion_style"),
            "image_source": final.get("image_source"),
            "image_urls": final.get("image_urls"),
            "image_paths": final.get("image_paths"),
            "selected_news_topic": final.get("selected_news_topic"),
            "news_sources": final.get("news_sources"),
            "caption": final.get("caption"),
            "hashtags": final.get("hashtags"),
            "subtitles": final.get("subtitles"),
        }


@app.get("/jobs")
async def list_jobs():
    """List all jobs with their statuses."""
    with jobs_lock:
        return [
            {
                "job_id": j["job_id"],
                "topic": j.get("topic"),
                "status": j["status"],
                "created_at": j["created_at"],
            }
            for j in jobs.values()
        ]


@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    """Delete a specific job and its associated files."""
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Job not found")

        job = jobs[job_id]

        # Don't allow deleting running jobs
        if job["status"] == "running":
            raise HTTPException(status_code=400, detail="Cannot delete a running job")

        # Optionally delete associated files
        for path_key in ("output_path", "thumbnail_path", "motion_graphics_path", "voice_audio_path"):
            path = job.get(path_key)
            if path and Path(path).exists():
                try:
                    Path(path).unlink()
                except OSError:
                    pass

        del jobs[job_id]

    return {"message": f"Job {job_id} deleted"}


@app.post("/jobs/cleanup")
async def cleanup_jobs():
    """Remove jobs older than JOB_RETENTION_HOURS."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=JOB_RETENTION_HOURS)
    removed = []

    with jobs_lock:
        to_remove = []
        for job_id, job in jobs.items():
            if job["status"] == "running":
                continue

            try:
                created = datetime.fromisoformat(job["created_at"].replace("Z", "+00:00"))
                if created < cutoff:
                    to_remove.append(job_id)
            except (ValueError, KeyError):
                continue

        for job_id in to_remove:
            job = jobs[job_id]
            # Clean up files
            for path_key in ("output_path", "thumbnail_path", "motion_graphics_path", "voice_audio_path"):
                path = job.get(path_key)
                if path and Path(path).exists():
                    try:
                        Path(path).unlink()
                    except OSError:
                        pass
            del jobs[job_id]
            removed.append(job_id)

    return {"removed": removed, "count": len(removed)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
