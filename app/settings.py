"""
Sanjeevani Triage System - Application Settings
================================================
Dynamic configuration loaded from .env file.
Change the .env file to switch models, adjust retrieval parameters,
or modify system behavior without touching any code.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
_env_path = Path(__file__).parent.parent / ".env"
# Ensure environment variables from .env overwrite existing values during reloads
# so changing LLM_PROVIDER / LLM_MODEL in .env takes effect without manual env manipulation.
load_dotenv(_env_path, override=True)

BASE_DIR = Path(__file__).parent.parent


class Settings:
    """Central configuration class for the entire Sanjeevani system."""

    # ─── HuggingFace ─────────────────────────────────────────────────────
    HF_TOKEN = os.getenv("HF_TOKEN", "")

    # ─── LLM Configuration ──────────────────────────────────────────────
    # Normalize and strip whitespace so trailing spaces in .env don't break matching
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "google").strip()
    LLM_MODEL = os.getenv("LLM_MODEL", "gemma-4-it").strip()
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4096"))
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
    LLM_TOP_P = float(os.getenv("LLM_TOP_P", "0.9"))
    LLM_REQUEST_TIMEOUT_SECONDS = int(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "3600"))

    # ─── Audio Transcription Configuration ──────────────────────────────
    # Options: "whisper", "gemma4"
    AUDIO_TRANSCRIPTION_MODEL = os.getenv("AUDIO_TRANSCRIPTION_MODEL", "whisper").strip()
    GEMMA_AUDIO_MODEL = os.getenv("GEMMA_AUDIO_MODEL", "google/gemma-4-E2B-it").strip()

    # Additional provider keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

    # ─── Retrieval Configuration ────────────────────────────────────────
    RETRIEVAL_ENGINE = os.getenv("RETRIEVAL_ENGINE", "hybrid")
    TOP_K = int(os.getenv("TOP_K", "10"))
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
    SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.3"))

    # ─── Server ─────────────────────────────────────────────────────────
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", "8000"))
    UI_PORT = int(os.getenv("UI_PORT", "8501"))

    # ─── Dataset ────────────────────────────────────────────────────────
    DATASET_DIR = BASE_DIR / os.getenv("DATASET_DIR", "dataset")
    CACHE_DIR = Path(os.getenv("CACHE_DIR", str(Path.home() / ".sanjeevani_triage_cache")))
    MAX_UPLOAD_SIZE = int(os.getenv("MAX_UPLOAD_SIZE", "52428800"))

    # ─── Logging ─────────────────────────────────────────────────────────
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    AUDIT_LOG_DIR = os.getenv("AUDIT_LOG_DIR", "logs/audit")

    # ─── Triage Logic ───────────────────────────────────────────────────
    DEFAULT_LOCATION = os.getenv("DEFAULT_LOCATION", "Hyderabad, Telangana")
    DIALECT_NORMALIZATION = os.getenv("DIALECT_NORMALIZATION", "true").lower() == "true"

    @classmethod
    def get_model_identifier(cls) -> str:
        """Return a human-readable model identifier."""
        return f"{cls.LLM_PROVIDER}/{cls.LLM_MODEL}"

    @classmethod
    def get_llm_kwargs(cls) -> dict:
        """Return LLM call parameters."""
        return {
            "model": cls.LLM_MODEL,
            "max_tokens": cls.LLM_MAX_TOKENS,
            "temperature": cls.LLM_TEMPERATURE,
            "top_p": cls.LLM_TOP_P,
        }
