"""
streamlit_app.py - Streamlit UI for AI Reel Generator.

Runs the existing LangGraph pipeline directly.
"""

import importlib.util
import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from graph import reel_graph
from nodes import _resolve_ffmpeg_executable
from state import (
    VALID_IMAGE_SOURCES,
    VALID_RENDERERS,
    VALID_STYLES,
    create_initial_state,
)


OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "./output"))
UPLOAD_AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".oga", ".webm", ".flac"}


def save_audio_upload(uploaded_file, job_id: str) -> tuple[str | None, str]:
    if uploaded_file is None:
        return None, ""

    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in UPLOAD_AUDIO_SUFFIXES:
        raise ValueError("Audio must be WAV, MP3, M4A, AAC, OGG, WEBM, or FLAC.")

    max_bytes = int(os.getenv("REEL_UPLOAD_MAX_MB", "100")) * 1024 * 1024
    data = uploaded_file.getbuffer()
    if len(data) > max_bytes:
        raise ValueError(f"Audio file is larger than {os.getenv('REEL_UPLOAD_MAX_MB', '100')} MB.")
    if len(data) <= 44:
        raise ValueError("Audio file is empty.")

    uploads_dir = OUTPUT_DIR / "uploads" / job_id
    uploads_dir.mkdir(parents=True, exist_ok=True)
    audio_path = uploads_dir / f"narration{suffix}"
    audio_path.write_bytes(data)
    return str(audio_path), uploaded_file.name


def render_health():
    checks = {
        "FFmpeg": bool(_resolve_ffmpeg_executable()),
        "Groq": bool(os.getenv("GROQ_API_KEY")),
        "Gemini": bool(os.getenv("GOOGLE_API_KEY")),
        "Tavily": bool(os.getenv("TAVILY_API_KEY")),
        "Google Images": bool(os.getenv("GOOGLE_CSE_API_KEY") and os.getenv("GOOGLE_CSE_CX")),
        "Edge TTS": importlib.util.find_spec("edge_tts") is not None,
    }

    st.sidebar.subheader("Runtime")
    for label, ok in checks.items():
        st.sidebar.write(f"{label}: {'ready' if ok else 'missing'}")


def output_name(path: str | None) -> str:
    if not path:
        return "reel.mp4"
    return Path(path).name


def show_result(final_state: dict):
    if final_state.get("completed"):
        st.success("Video created.")
    else:
        st.error("Generation did not finish.")

    output_path = final_state.get("output_path")
    if output_path and Path(output_path).exists():
        st.video(output_path)
        st.download_button(
            "Download MP4",
            data=Path(output_path).read_bytes(),
            file_name=output_name(output_path),
            mime="video/mp4",
        )

    if final_state.get("image_paths"):
        st.caption(f"Images used: {len(final_state.get('image_paths', []))}")

    if final_state.get("errors"):
        st.warning("\n".join(str(error) for error in final_state.get("errors", [])))


def run_generation(
    *,
    input_mode: str,
    topic: str,
    script: str,
    audio_file,
    style: str,
    duration: float,
    language: str,
    renderer: str,
    image_source: str,
    image_query: str,
    prefer_ai_images: bool,
):
    job_id = str(uuid.uuid4())[:8]
    source_audio_path, source_audio_filename = save_audio_upload(audio_file, job_id)

    state = create_initial_state(
        topic=topic,
        style=style,
        duration=duration,
        language=language,
        renderer=renderer,
        audio_enabled=True,
        image_source=image_source,
        prefer_ai_images=prefer_ai_images,
        image_query=image_query,
        latest_news=False,
        input_mode=input_mode,
        source_script=script,
        source_audio_path=source_audio_path,
        source_audio_filename=source_audio_filename,
        job_id=job_id,
    )

    return reel_graph.invoke(state)


st.set_page_config(page_title="AI Reel Generator", page_icon="video_camera", layout="wide")

st.title("AI Reel Generator")
render_health()

mode_label = st.radio(
    "Input",
    ["Topic", "Script", "Audio"],
    horizontal=True,
)
input_mode = mode_label.lower()

with st.form("generator"):
    left, right = st.columns([2, 1])

    with left:
        topic = st.text_input(
            "Topic or image idea",
            value="",
            placeholder="Example: ancient Islamic history, study motivation, AI tools",
        )

        script = ""
        audio_file = None
        duration = 30.0

        if input_mode == "topic":
            duration = float(st.slider("Duration", 15, 60, 30))
        elif input_mode == "script":
            script = st.text_area("Script", height=240, placeholder="Paste your full narration script here.")
        else:
            audio_file = st.file_uploader(
                "Audio",
                type=[suffix.lstrip(".") for suffix in sorted(UPLOAD_AUDIO_SUFFIXES)],
            )
            script = st.text_area(
                "Script or transcript",
                height=180,
                placeholder="Required. Paste the audio script/transcript so AI can extract Tavily/Google image keywords.",
            )

        image_query = st.text_input(
            "Online image search query",
            value="",
            placeholder="Leave empty to use the script, topic, or audio filename",
        )

    with right:
        style = st.selectbox("Style", VALID_STYLES, index=VALID_STYLES.index("auto"))
        language = st.selectbox("Language", ["english", "bangla", "arabic"], index=0)
        renderer = st.selectbox("Renderer", VALID_RENDERERS, index=VALID_RENDERERS.index(os.getenv("REEL_RENDERER", "auto")) if os.getenv("REEL_RENDERER", "auto") in VALID_RENDERERS else 0)
        image_options = [source for source in VALID_IMAGE_SOURCES if source != "none"] if input_mode == "audio" else list(VALID_IMAGE_SOURCES)
        image_source = st.selectbox("Images", image_options, index=0)
        prefer_ai_images = st.checkbox("Prefer AI images", value=False)

    submitted = st.form_submit_button("Create Video", type="primary")

if submitted:
    try:
        if input_mode == "topic" and not topic.strip():
            raise ValueError("Add a topic.")
        if input_mode == "script" and not script.strip():
            raise ValueError("Paste a script.")
        if input_mode == "audio" and audio_file is None:
            raise ValueError("Upload an audio file.")
        if input_mode == "audio" and not script.strip():
            raise ValueError("Paste the script/transcript for the audio so images match the content.")

        with st.status("Generating video...", expanded=True) as status:
            st.write("Running pipeline")
            final = run_generation(
                input_mode=input_mode,
                topic=topic,
                script=script,
                audio_file=audio_file,
                style=style,
                duration=duration,
                language=language,
                renderer=renderer,
                image_source=image_source,
                image_query=image_query,
                prefer_ai_images=prefer_ai_images,
            )
            status.update(label="Generation complete", state="complete", expanded=False)
        show_result(final)
    except Exception as exc:
        st.error(str(exc))
