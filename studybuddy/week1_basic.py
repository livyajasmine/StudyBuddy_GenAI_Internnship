"""Week 1 Deliverable: Minimal single-turn StudyBuddy terminal chatbot.

Run with:
    python week1_basic.py

Features:
- Loads GEMINI_API_KEY safely from `.env` using `python-dotenv`.
- Wraps the Gemini API call in `ask_llm(prompt)` with try/except error handling.
- Stretch goal: lets you pick a subject at startup so answers stay on-topic.
- Type `quit` to exit cleanly.
"""

from __future__ import annotations

from llm_client import ask_llm
from prompts import build_system_prompt


def main() -> None:
    print("=" * 55)
    print("  StudyBuddy (Week 1) - Single-Turn Terminal Chatbot")
    print("=" * 55)

    subject = input("Pick a subject to focus on (or press Enter for general): ").strip()
    system_instruction = build_system_prompt(subject or None)
    if subject:
        print(f"Great! Focused on: {subject}")
    print("Type your study question below, or type 'quit' to exit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! Happy studying!")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            print("Goodbye! Happy studying!")
            break

        reply = ask_llm(question, system_instruction=system_instruction)
        print(f"\nStudyBuddy:\n{reply}\n")


if __name__ == "__main__":
    main()
