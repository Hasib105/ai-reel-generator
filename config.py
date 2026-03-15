"""
config.py — Central runtime configuration

Keeps model names and media settings in one place so nodes and agents
don't need hardcoded defaults.
"""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    """Environment-backed app settings."""

    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
    gemini_tts_model: str = os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
    gemini_stt_model: str = os.getenv("GEMINI_STT_MODEL", "gemini-2.5-flash-preview")
    gemini_tts_voice: str = os.getenv("GEMINI_TTS_VOICE", "Kore")
    gemini_tts_sample_rate: int = int(os.getenv("GEMINI_TTS_SAMPLE_RATE", "24000"))


settings = Settings()
