"""Reusable system prompt and prompt templates for StudyBuddy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

DEFAULT_SYSTEM_PROMPT = (
    "You are StudyBuddy, a friendly, patient, and accurate AI study assistant "
    "for a college student.\n"
    "Rules you must follow:\n"
    "1. Explain concepts clearly with simple examples, bullet points, or analogies when helpful.\n"
    "2. Keep answers concise, structured, and exam-friendly.\n"
    "3. If you do not know an answer or are unsure, say so honestly instead of guessing.\n"
    "4. Stay focused on academic, technical, and study-related topics. Politely decline "
    "unsafe, harmful, or clearly off-topic requests."
)


def build_system_prompt(subject: str | None = None) -> str:
    """Return the system prompt, optionally scoped to a specific subject."""
    if subject and subject.strip():
        clean_subject = subject.strip()
        return (
            f"Current focus subject: {clean_subject}. Prioritize examples, terminology, "
            f"and revision tips relevant to {clean_subject}, while still reminding the "
            f"student if a question falls outside {clean_subject}.\n\n"
            f"{DEFAULT_SYSTEM_PROMPT}"
        )
    return DEFAULT_SYSTEM_PROMPT


def explain_concept(topic: str, level: str = "college beginner") -> str:
    """Prompt template that asks for a structured, easy-to-revise explanation."""
    clean_topic = topic.strip()
    return (
        f"Explain the topic '{clean_topic}' for a {level} student.\n"
        "Structure your response as:\n"
        "1. Simple 1-2 sentence definition\n"
        "2. How it works (3-5 concise bullet points)\n"
        "3. One relatable real-world example or short code/SQL snippet if relevant\n"
        "4. One common exam mistake or key takeaway to remember\n"
        "If you aren't sure about a detail, say so instead of guessing."
    )


def quiz_me(topic: str, num_questions: int = 5) -> str:
    """Prompt template that generates a short practice quiz with an answer key."""
    clean_topic = topic.strip()
    count = max(1, min(int(num_questions), 10))
    return (
        f"Create a {count}-question multiple-choice revision quiz on '{clean_topic}' "
        "for a college student.\n"
        "Format:\n"
        "- Number each question Q1..Q{n} with options A), B), C), D).\n"
        "- Keep questions conceptually clear and exam-relevant.\n"
        "- Put a separate 'Answer Key' section at the very end with a 1-line "
        "explanation for each correct option."
    ).replace("{n}", str(count))


def rag_prompt(question: str, chunks: Sequence[dict[str, Any] | str]) -> str:
    """Build a strictly grounded RAG prompt from retrieved study note chunks."""
    if not chunks:
        context_block = "(No matching excerpts were found in the loaded study notes.)"
    else:
        formatted_parts: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            if isinstance(chunk, dict):
                source = chunk.get("source", "notes")
                score = chunk.get("score")
                text = chunk.get("text", "").strip()
                header = f"[Source {idx}: {source}"
                if isinstance(score, (int, float)):
                    header += f" | similarity={score:.3f}"
                header += "]"
                formatted_parts.append(f"{header}\n{text}")
            else:
                formatted_parts.append(f"[Source {idx}]\n{str(chunk).strip()}")
        context_block = "\n\n---\n\n".join(formatted_parts)

    return (
        "Answer the student's question using ONLY the study note excerpts provided below.\n"
        "Strict grounding rules:\n"
        "- Do NOT bring in outside facts not supported by the excerpts.\n"
        "- If the excerpts do not contain enough information to answer the question, "
        "reply clearly: \"This is not covered in my notes.\"\n"
        "- Mention which source file(s) supported your answer when relevant.\n\n"
        f"STUDY NOTE EXCERPTS:\n{context_block}\n\n"
        f"STUDENT QUESTION: {question.strip()}\n\n"
        "GROUNDED ANSWER:"
    )


def topic_guardrail_prompt(question: str) -> str:
    """Prompt asking the LLM to classify whether a question is study-related."""
    return (
        "You are a strict topic classifier for a college study assistant chatbot.\n"
        "Determine if the following message is an appropriate academic, technical, "
        "programming, science, math, or study-skills question.\n"
        "Reply with ONLY a single word: YES or NO.\n\n"
        f"Message: {question.strip()}"
    )
