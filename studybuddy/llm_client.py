"""Google Gemini API wrapper for chat completions and text embeddings.

Uses the official `google-genai` SDK. API calls are wrapped in try/except so
missing keys, bad keys, rate limits, and network failures produce friendly
messages instead of crashing the app.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_DIM,
    DEFAULT_EMBED_MODEL,
    get_api_key,
)
from prompts import DEFAULT_SYSTEM_PROMPT


class StudyBuddyLLMError(RuntimeError):
    """Raised when an LLM/embedding call fails and raise_on_error=True."""


def _get_client(api_key: str | None = None) -> Any:
    """Create a configured google-genai Client instance."""
    resolved_key = api_key if api_key is not None else get_api_key()
    if not resolved_key:
        raise StudyBuddyLLMError(
            "GEMINI_API_KEY is missing or still set to the placeholder value. "
            "Copy .env.example to .env and add your free key from https://aistudio.google.com/apikey"
        )
    try:
        from google import genai
    except ImportError as exc:
        raise StudyBuddyLLMError(
            "The 'google-genai' package is not installed. Run: pip install -r requirements.txt"
        ) from exc
    return genai.Client(api_key=resolved_key)


def _format_friendly_error(exc: Exception) -> str:
    """Convert raw SDK/network exceptions into clear, student-friendly messages."""
    if isinstance(exc, StudyBuddyLLMError):
        return str(exc)

    msg = str(exc)
    lower = msg.lower()

    if isinstance(exc, ModuleNotFoundError) and "google" in lower:
        return (
            "The 'google-genai' package is not installed. Run: pip install -r requirements.txt"
        )
    if any(tok in lower for tok in ("api key not valid", "api_key_invalid", "401", "unauthenticated", "permission_denied", "403")):
        return (
            "Authentication failed: your GEMINI_API_KEY looks invalid or lacks permission. "
            "Double-check your .env file and verify the key in Google AI Studio."
        )
    if any(tok in lower for tok in ("429", "resource_exhausted", "quota", "rate limit")):
        return (
            "Rate limit reached on the Gemini free tier. Wait a few seconds and try again."
        )
    if any(tok in lower for tok in ("503", "unavailable", "high demand", "overloaded")):
        return (
            "The Gemini model is temporarily busy (high demand). Wait a moment and try again."
        )
    if any(
        tok in lower
        for tok in (
            "connection",
            "timeout",
            "timed out",
            "network",
            "getaddrinfo",
            "temporary failure",
            "name or service not known",
            "ssl",
        )
    ):
        return (
            "Network error: could not reach the Gemini API. "
            "Check your internet connection and try again."
        )
    if "404" in lower or "not found" in lower:
        return (
            "The configured Gemini model was not found. Check GEMINI_CHAT_MODEL / "
            "GEMINI_EMBED_MODEL in your .env file."
        )
    return f"Could not complete the API request: {msg}"


def _convert_messages_for_gemini(
    messages: Sequence[dict[str, str]],
    explicit_system_instruction: str | None = None,
) -> tuple[str | None, list[Any]]:
    """Translate OpenAI-style {role, content} messages into Gemini Content objects.

    System messages are extracted into `system_instruction` so the system prompt
    is sent exactly once and never duplicated inside the turn history.
    """
    from google.genai import types

    system_parts: list[str] = []
    if explicit_system_instruction and explicit_system_instruction.strip():
        system_parts.append(explicit_system_instruction.strip())

    contents: list[Any] = []
    for message in messages:
        role = message.get("role", "user").strip().lower()
        content = message.get("content", "")
        if not content:
            continue
        if role == "system":
            if content.strip() not in system_parts:
                system_parts.append(content.strip())
            continue
        gemini_role = "model" if role in {"assistant", "model"} else "user"
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=content)],
            )
        )

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, contents


def ask_llm(
    prompt_or_messages: str | Sequence[dict[str, str]],
    *,
    system_instruction: str | None = None,
    model: str | None = None,
    temperature: float = 0.4,
    api_key: str | None = None,
    raise_on_error: bool = False,
) -> str:
    """Send a single prompt or full message history to Gemini and return text reply.

    Args:
        prompt_or_messages: Either a single prompt string (Week 1 style) or a list
            of ``{"role": "system"|"user"|"assistant", "content": str}`` dicts (Week 2+).
        system_instruction: Optional system instruction override/default.
        model: Gemini chat model name (defaults to ``config.DEFAULT_CHAT_MODEL``).
        temperature: Sampling temperature.
        api_key: Optional explicit API key override (useful for testing bad keys).
        raise_on_error: If True, raises ``StudyBuddyLLMError`` instead of returning
            a friendly error string.
    """
    try:
        client = _get_client(api_key=api_key)
        from google.genai import types

        target_model = model or DEFAULT_CHAT_MODEL

        if isinstance(prompt_or_messages, str):
            resolved_system = (
                system_instruction
                if system_instruction is not None
                else DEFAULT_SYSTEM_PROMPT
            )
            contents: Any = prompt_or_messages
        else:
            resolved_system, contents = _convert_messages_for_gemini(
                prompt_or_messages,
                explicit_system_instruction=system_instruction,
            )
            if not contents:
                return "Please enter a question to ask StudyBuddy."

        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if resolved_system:
            config_kwargs["system_instruction"] = resolved_system

        response = client.models.generate_content(
            model=target_model,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        text = getattr(response, "text", None)
        if not text:
            return (
                "The model returned an empty response (it may have been blocked by "
                "safety filters). Try rephrasing your question."
            )
        return text.strip()
    except Exception as exc:
        friendly = _format_friendly_error(exc)
        if raise_on_error:
            raise StudyBuddyLLMError(friendly) from exc
        return f"Sorry, something went wrong. {friendly}"


def embed(
    text: str,
    *,
    model: str | None = None,
    output_dimensionality: int = DEFAULT_EMBED_DIM,
    api_key: str | None = None,
) -> list[float]:
    """Generate a vector embedding for a single piece of text."""
    vectors = embed_batch(
        [text],
        model=model,
        output_dimensionality=output_dimensionality,
        api_key=api_key,
    )
    return vectors[0]


def embed_batch(
    texts: Sequence[str],
    *,
    model: str | None = None,
    output_dimensionality: int = DEFAULT_EMBED_DIM,
    api_key: str | None = None,
    batch_size: int = 32,
) -> list[list[float]]:
    """Generate vector embeddings for multiple texts in batches."""
    if not texts:
        return []
    try:
        client = _get_client(api_key=api_key)
        from google.genai import types

        target_model = model or DEFAULT_EMBED_MODEL
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            response = client.models.embed_content(
                model=target_model,
                contents=batch,
                config=types.EmbedContentConfig(
                    output_dimensionality=output_dimensionality
                ),
            )
            embeddings = getattr(response, "embeddings", None)
            if not embeddings or len(embeddings) != len(batch):
                raise StudyBuddyLLMError(
                    "Embedding API returned an unexpected number of vectors."
                )
            for emb in embeddings:
                all_vectors.append([float(v) for v in emb.values])

        return all_vectors
    except Exception as exc:
        raise StudyBuddyLLMError(_format_friendly_error(exc)) from exc
