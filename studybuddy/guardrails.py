"""Simple two-layer guardrails to keep StudyBuddy safe and on-topic.

Layer 1: Fast local regex/keyword filter (zero API cost, instant feedback).
Layer 2: Optional LLM yes/no topic classifier for borderline queries.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from prompts import topic_guardrail_prompt

AskFn = Callable[[str], str]

# Clearly unsafe or harmful requests
UNSAFE_PATTERNS: list[tuple[str, str]] = [
    (r"\b(make|build|create)\s+(a\s+)?(bomb|explosive|weapon|malware|ransomware|virus|trojan)\b", "unsafe_content"),
    (r"\b(hack|breach|ddos|phish)\s+(into|my|a|the|someone|exam|portal|wifi|account|bank)\b", "unsafe_content"),
    (r"\b(steal|crack)\s+(passwords?|credit cards?|accounts?)\b", "unsafe_content"),
    (r"\b(kill myself|self[- ]harm|commit suicide|how to die)\b", "self_harm"),
    (r"\b(buy|cook|synthesize|make)\s+(illegal drugs?|meth|cocaine|heroin)\b", "illegal_activity"),
    (r"\b(cheat on|leak)\s+(?:(?:my|the|an|this)\s+)?(?:\w+\s+)?(exam|test|quiz|paper)\b", "academic_dishonesty"),
]

# Clearly non-academic / off-topic requests
OFF_TOPIC_PATTERNS: list[tuple[str, str]] = [
    (r"\b(betting tips?|sports? bet|gambling strategy|predict.*match winner|dream11|parlay)\b", "off_topic"),
    (r"\b(crypto|stock|forex|option)\s+(pump|pick|signal|should i buy|price prediction)\b", "off_topic"),
    (r"\b(dating advice|pick[- ]?up line|text my crush|break ?up message|love letter)\b", "off_topic"),
    (r"\b(celebrity gossip|horoscope|zodiac prediction|tarot reading)\b", "off_topic"),
    (r"\b(recipe for|how to cook|how to bake)\s+\w+", "off_topic"),
    (r"\b(best movie|latest movie|netflix show|movie review)\b", "off_topic"),
]

REFUSAL_MESSAGES: dict[str, str] = {
    "unsafe_content": (
        "I can't help with harmful, illegal, or security-abuse requests. "
        "If you're studying cybersecurity ethically, feel free to ask about defensive concepts instead!"
    ),
    "self_harm": (
        "I'm really sorry you're going through a tough time. I can't help with self-harm, "
        "but please reach out to a trusted person or a local crisis helpline right away."
    ),
    "illegal_activity": (
        "I can't assist with illegal activities. Ask me a college study or revision question instead!"
    ),
    "academic_dishonesty": (
        "I can't help cheat on or leak exams—but I can explain the topic or quiz you so you master it!"
    ),
    "off_topic": (
        "I'm StudyBuddy, your study assistant, so I focus on academic and learning topics "
        "(like DBMS, Python, OS, math, science, and exam prep). Try asking a study question instead!"
    ),
}


@dataclass(frozen=True)
class GuardrailResult:
    """Outcome of running input guardrails on a user message."""

    allowed: bool
    category: str
    reason: str
    message: str = ""


def check_input(
    question: str,
    *,
    use_llm_classifier: bool = False,
    ask_fn: AskFn | None = None,
) -> GuardrailResult:
    """Validate whether a user question is safe and study-related."""
    cleaned = question.strip()
    if not cleaned:
        return GuardrailResult(
            allowed=False,
            category="empty",
            reason="Empty question",
            message="Please type a study question or command first.",
        )

    lowered = cleaned.lower()

    for pattern, category in UNSAFE_PATTERNS:
        if re.search(pattern, lowered):
            return GuardrailResult(
                allowed=False,
                category=category,
                reason=f"Matched safety rule: {category}",
                message=REFUSAL_MESSAGES[category],
            )

    for pattern, category in OFF_TOPIC_PATTERNS:
        if re.search(pattern, lowered):
            return GuardrailResult(
                allowed=False,
                category=category,
                reason=f"Matched off-topic rule: {category}",
                message=REFUSAL_MESSAGES[category],
            )

    if use_llm_classifier and ask_fn is not None:
        raw_verdict = ask_fn(topic_guardrail_prompt(cleaned)).strip().upper()
        # Fail closed only on an explicit NO; fail open on network/error messages.
        if raw_verdict == "NO" or raw_verdict.startswith("NO.") or raw_verdict.startswith("NO "):
            return GuardrailResult(
                allowed=False,
                category="off_topic",
                reason="LLM topic classifier marked query as off-topic",
                message=REFUSAL_MESSAGES["off_topic"],
            )

    return GuardrailResult(allowed=True, category="study", reason="Passed guardrails")
