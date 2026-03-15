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
from pathlib import Path
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from graph import reel_graph
from state import ReelState

app = FastAPI(
    title="AI Reel Generator",
    description="Generate viral short-form video scripts and reels using Gemini + LangGraph + Tavily",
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


# ─────────────────────────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────────────────────────

class ReelRequest(BaseModel):
    topic: str = Field(..., example="How AI is replacing jobs in 2025")
    style: str = Field("viral", example="viral")          # viral | educational | storytelling
    duration: int = Field(30, ge=15, le=60, example=30)   # seconds
    language: str = Field("english", example="english")

class JobStatus(BaseModel):
    job_id: str
    status: str          # pending | running | done | failed
    current_step: str
    created_at: str
    output_path: Optional[str] = None
    thumbnail_path: Optional[str] = None
    script_preview: Optional[str] = None
    motion_style: Optional[str] = None
    caption: Optional[str] = None
    hashtags: Optional[list] = None
    errors: Optional[list] = None


# ─────────────────────────────────────────────────────────────
# Background Job Runner
# ─────────────────────────────────────────────────────────────

async def run_pipeline(job_id: str, request: ReelRequest):
    """Run the LangGraph pipeline in the background."""
    jobs[job_id]["status"] = "running"

    initial_state: ReelState = {
        "topic": request.topic,
        "style": request.style,
        "duration": request.duration,
        "language": request.language,
        "research_results": [],
        "research_summary": "",
        "hook": "",
        "script": "",
        "subtitles": [],
        "caption": "",
        "hashtags": [],
        "cta": "",
        "motion_style": "",
        "video_query": "",
        "background_video_path": None,
        "voice_audio_path": None,
        "music_path": None,
        "srt_path": None,
        "output_path": None,
        "thumbnail_path": None,
        "errors": [],
        "current_step": "starting",
        "completed": False,
    }

    try:
        # Run LangGraph pipeline
        loop = asyncio.get_event_loop()
        final_state = await loop.run_in_executor(
            None,
            lambda: reel_graph.invoke(initial_state)
        )

        jobs[job_id].update({
            "status": "done" if final_state.get("completed") else "failed",
            "current_step": final_state.get("current_step", "unknown"),
            "output_path": final_state.get("output_path"),
            "thumbnail_path": final_state.get("thumbnail_path"),
            "script_preview": final_state.get("hook", "") + " " + final_state.get("script", "")[:150],
            "motion_style": final_state.get("motion_style"),
            "caption": final_state.get("caption"),
            "hashtags": final_state.get("hashtags"),
            "errors": final_state.get("errors", []),
            "final_state": final_state,
        })

    except Exception as e:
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
    return {
        "status": "ok",
        "gemini_key": bool(os.getenv("GOOGLE_API_KEY")),
        "tavily_key": bool(os.getenv("TAVILY_API_KEY")),
        "pexels_key": bool(os.getenv("PEXELS_API_KEY")),
    }


@app.post("/generate", response_model=JobStatus)
async def generate_reel(request: ReelRequest, background_tasks: BackgroundTasks):
    """Start an async reel generation job."""
    job_id = str(uuid.uuid4())[:8]

    jobs[job_id] = {
        "job_id": job_id,
        "status": "pending",
        "current_step": "queued",
        "created_at": datetime.utcnow().isoformat(),
        "topic": request.topic,
        "output_path": None,
        "thumbnail_path": None,
        "errors": [],
    }

    background_tasks.add_task(run_pipeline, job_id, request)

    return JobStatus(**jobs[job_id])


@app.get("/status/{job_id}", response_model=JobStatus)
async def get_status(job_id: str):
    """Poll the status of a generation job."""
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
        script_preview=job.get("script_preview"),
        motion_style=job.get("motion_style"),
        caption=job.get("caption"),
        hashtags=job.get("hashtags"),
        errors=job.get("errors"),
    )


@app.get("/download/{job_id}")
async def download_reel(job_id: str):
    """Download the finished reel MP4."""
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
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    final = job.get("final_state", {})

    return {
        "hook": final.get("hook"),
        "script": final.get("script"),
        "cta": final.get("cta"),
        "motion_style": final.get("motion_style"),
        "caption": final.get("caption"),
        "hashtags": final.get("hashtags"),
        "subtitles": final.get("subtitles"),
    }


@app.get("/jobs")
async def list_jobs():
    """List all jobs with their statuses."""
    return [
        {
            "job_id": j["job_id"],
            "topic": j.get("topic"),
            "status": j["status"],
            "created_at": j["created_at"],
        }
        for j in jobs.values()
    ]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
