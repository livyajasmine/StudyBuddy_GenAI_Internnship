"""Conversation memory with pinned system prompt, trimming, and JSON save/load."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from config import DEFAULT_MAX_HISTORY, SAVED_CHATS_DIR
from prompts import build_system_prompt


class Conversation:
    """Stores chat turns as ``{role, content}`` dicts while keeping index 0 pinned.

    The system prompt is always kept at ``messages[0]`` and is never dropped
    when old turns are trimmed.
    """

    def __init__(
        self,
        system_prompt: str | None = None,
        max_messages: int = DEFAULT_MAX_HISTORY,
        subject: str | None = None,
    ) -> None:
        if max_messages < 2:
            raise ValueError("max_messages must be at least 2 to hold a user/assistant turn.")
        self.subject: str | None = subject.strip() if subject and subject.strip() else None
        self.max_messages: int = int(max_messages)
        resolved_system = (
            system_prompt.strip()
            if system_prompt and system_prompt.strip()
            else build_system_prompt(self.subject)
        )
        self.messages: list[dict[str, str]] = [
            {"role": "system", "content": resolved_system}
        ]

    @property
    def system_prompt(self) -> str:
        """Return the pinned system prompt at index 0."""
        return self.messages[0]["content"]

    @property
    def message_count(self) -> int:
        """Number of non-system messages currently kept in memory."""
        return max(0, len(self.messages) - 1)

    @property
    def turn_count(self) -> int:
        """Number of user messages currently kept in memory."""
        return sum(1 for msg in self.messages[1:] if msg["role"] == "user")

    def set_subject(self, subject: str | None) -> None:
        """Update the active subject and rewrite only the pinned system prompt."""
        self.subject = subject.strip() if subject and subject.strip() else None
        self.messages[0] = {
            "role": "system",
            "content": build_system_prompt(self.subject),
        }

    def set_system_prompt(self, system_prompt: str) -> None:
        """Replace the pinned system prompt at index 0 without duplicating it."""
        self.messages[0] = {"role": "system", "content": system_prompt.strip()}

    def add_message(self, role: str, content: str) -> None:
        """Append a message and trim older non-system turns if needed."""
        normalized_role = role.strip().lower()
        if normalized_role not in {"system", "user", "assistant"}:
            raise ValueError(f"Unsupported message role: {role!r}")

        if normalized_role == "system":
            # Never duplicate system prompts inside history; keep pinned at index 0.
            self.set_system_prompt(content)
            return

        self.messages.append({"role": normalized_role, "content": content})
        self._trim()

    def _trim(self) -> None:
        """Keep the system prompt at index 0 plus the last ``max_messages`` messages."""
        system_msg = self.messages[0]
        history = self.messages[1:]
        if len(history) > self.max_messages:
            history = history[-self.max_messages :]
        self.messages = [system_msg, *history]

    def get_messages(self) -> list[dict[str, str]]:
        """Return a shallow copy of the full message list including system prompt."""
        return [dict(msg) for msg in self.messages]

    def get_history(self) -> list[dict[str, str]]:
        """Return only non-system messages (useful for displaying in a UI)."""
        return [dict(msg) for msg in self.messages[1:]]

    def clear(self) -> None:
        """Erase conversation turns while keeping the pinned system prompt."""
        self.messages = [self.messages[0]]

    def to_dict(self) -> dict:
        """Serialize the conversation state to a JSON-friendly dictionary."""
        return {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "subject": self.subject,
            "max_messages": self.max_messages,
            "messages": self.get_messages(),
        }

    def save(self, filepath: str | Path | None = None) -> Path:
        """Save conversation history to a JSON file (Week 2 stretch goal)."""
        if filepath is None:
            SAVED_CHATS_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            target = SAVED_CHATS_DIR / f"chat_{stamp}.json"
        else:
            candidate = Path(filepath)
            target = candidate if candidate.parent != Path(".") else SAVED_CHATS_DIR / candidate
            target.parent.mkdir(parents=True, exist_ok=True)

        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    @classmethod
    def load(cls, filepath: str | Path) -> Conversation:
        """Resume a conversation previously saved with :meth:`save`."""
        candidate = Path(filepath)
        if not candidate.exists():
            alt = SAVED_CHATS_DIR / candidate
            if alt.exists():
                candidate = alt
            else:
                raise FileNotFoundError(f"Saved conversation not found: {filepath}")

        data = json.loads(candidate.read_text(encoding="utf-8"))
        raw_messages = data.get("messages", [])
        max_messages = int(data.get("max_messages", DEFAULT_MAX_HISTORY))
        subject = data.get("subject")

        system_prompt = None
        for msg in raw_messages:
            if msg.get("role") == "system":
                system_prompt = msg.get("content")
                break

        conv = cls(system_prompt=system_prompt, max_messages=max_messages, subject=subject)
        for msg in raw_messages:
            role = msg.get("role", "").lower()
            content = msg.get("content", "")
            if role in {"user", "assistant"}:
                conv.add_message(role, content)
        return conv
