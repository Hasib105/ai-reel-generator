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
    def groq_api_key(self) -> str:
        return os.getenv("GROQ_API_KEY", "")

    @property
    def groq_research_model(self) -> str:
        return os.getenv("GROQ_RESEARCH_MODEL", "groq/compound-mini")

    @property
    def groq_script_model(self) -> str:
        return os.getenv("GROQ_SCRIPT_MODEL", "llama-3.3-70b-versatile")

    @property
    def groq_tts_model(self) -> str:
        return os.getenv("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english")

    @property
    def groq_tts_voice(self) -> str:
        return os.getenv("GROQ_TTS_VOICE", "hannah")

    @property
    def edge_tts_voice(self) -> str:
        return os.getenv("EDGE_TTS_VOICE", "bn-BD-PradeepNeural")

    @property
    def edge_tts_rate(self) -> str:
        return os.getenv("EDGE_TTS_RATE", "+0%")

    @property
    def edge_tts_volume(self) -> str:
        return os.getenv("EDGE_TTS_VOLUME", "+0%")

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

    @property
    def google_cse_api_key(self) -> str:
        return os.getenv("GOOGLE_CSE_API_KEY", "")

    @property
    def google_cse_cx(self) -> str:
        return os.getenv("GOOGLE_CSE_CX", "")

    @property
    def google_cse_safe(self) -> str:
        return os.getenv("GOOGLE_CSE_SAFE", "active")

    @property
    def google_cse_num(self) -> int:
        return int(os.getenv("GOOGLE_CSE_NUM", "8"))

    @property
    def google_cse_img_size(self) -> str:
        return os.getenv("GOOGLE_CSE_IMG_SIZE", "large")

    @property
    def google_cse_img_type(self) -> str:
        return os.getenv("GOOGLE_CSE_IMG_TYPE", "photo")

    @property
    def google_cse_rights(self) -> str:
        return os.getenv("GOOGLE_CSE_RIGHTS", "")

    @property
    def reel_image_source(self) -> str:
        return os.getenv("REEL_IMAGE_SOURCE", "auto")

    @property
    def latest_news_query(self) -> str:
        return os.getenv(
            "LATEST_NEWS_QUERY",
            "top latest breaking news today from reliable news outlets",
        )

    @property
    def latest_news_country(self) -> str:
        return os.getenv("LATEST_NEWS_COUNTRY", "")

    @property
    def latest_news_max_results(self) -> int:
        return int(os.getenv("LATEST_NEWS_MAX_RESULTS", "10"))


settings = Settings()
