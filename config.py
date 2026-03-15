"""
config.py — Central runtime configuration

Keeps model names and media settings in one place so nodes and agents
don't need hardcoded defaults.

Note: Properties evaluate env vars at access time, allowing runtime changes.
"""

import os


class Settings:
    """Environment-backed app settings with runtime evaluation."""

    @property
    def google_api_key(self) -> str:
        return os.getenv("GOOGLE_API_KEY", "")

    @property
    def gemini_model(self) -> str:
        return os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")

    @property
    def gemini_tts_model(self) -> str:
        return os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")

    @property
    def gemini_stt_model(self) -> str:
        return os.getenv("GEMINI_STT_MODEL", "gemini-2.5-flash-preview")

    @property
    def gemini_tts_voice(self) -> str:
        return os.getenv("GEMINI_TTS_VOICE", "Kore")

    @property
    def gemini_tts_sample_rate(self) -> int:
        return int(os.getenv("GEMINI_TTS_SAMPLE_RATE", "24000"))


settings = Settings()
