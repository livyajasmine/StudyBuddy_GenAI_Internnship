"""Central configuration loader for StudyBuddy.

Reads environment variables from a local `.env` file using python-dotenv
so API keys never live in source code.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # Allows offline unit tests before `pip install -r requirements.txt`
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False

BASE_DIR = Path(__file__).resolve().parent
NOTES_DIR = BASE_DIR / "notes"
SAVED_CHATS_DIR = BASE_DIR / "saved_chats"
CACHE_DIR = BASE_DIR / "cache"
FEEDBACK_LOG_PATH = BASE_DIR / "feedback.jsonl"

# Load `.env` from the project root if it exists
load_dotenv(BASE_DIR / ".env")

DEFAULT_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
DEFAULT_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
DEFAULT_EMBED_DIM = int(os.getenv("GEMINI_EMBED_DIM", "768"))
DEFAULT_MAX_HISTORY = int(os.getenv("MAX_HISTORY_MESSAGES", "10"))
DEFAULT_CACHE_PATH = BASE_DIR / os.getenv("EMBED_CACHE_PATH", "cache/embeddings_cache.json")


def get_api_key() -> str | None:
    """Return the configured Gemini API key, or None if missing/placeholder."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY")
    if not key:
        return None
    cleaned = key.strip()
    if not cleaned or cleaned.lower() in {"your_gemini_api_key_here", "your_api_key_here"}:
        return None
    return cleaned
