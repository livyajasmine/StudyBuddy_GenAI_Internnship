"""StudyBuddy Terminal Chatbot (Weeks 1–4 features unified).

Supports:
- Subject selection at startup (Week 1 stretch goal)
- Conversation memory with pinned system prompt & auto-trimming (Week 2)
- `/explain <topic>` and `/quiz [N] <topic>` prompt templates (Week 2)
- `/save [filename]` and `/load <filename>` JSON chat persistence (Week 2 stretch)
- `/notes <question>` grounded RAG answers with source chunks (Week 3 + stretch)
- Input guardrails to refuse unsafe or off-topic questions (Week 4)
"""

from __future__ import annotations

import re

from config import DEFAULT_MAX_HISTORY, NOTES_DIR
from guardrails import check_input
from llm_client import StudyBuddyLLMError, ask_llm
from memory import Conversation
from prompts import explain_concept, quiz_me, rag_prompt
from rag import NotesIndex

HELP_TEXT = """
Available commands:
  <any question>         Ask StudyBuddy using conversation memory
  /explain <topic>       Structured beginner-friendly explanation
  /quiz [N] <topic>      Practice MCQ quiz (default N=5, max 10)
  /notes <question>      Answer ONLY from your study notes in notes/ (RAG)
  /subject <name|none>   Change or clear the focus subject
  /save [filename]       Save conversation history to saved_chats/ as JSON
  /load <filename>       Resume a saved conversation from JSON
  /clear                 Clear chat history (keeps system prompt)
  /status                Show current subject, memory size, and indexed notes
  /help                  Show this help menu
  quit                   Exit StudyBuddy
""".strip()


def _parse_quiz_args(raw: str) -> tuple[int, str]:
    """Parse `/quiz [N] <topic>` into `(num_questions, topic)`."""
    match = re.match(r"^(\d+)\s+(.+)$", raw.strip())
    if match:
        count = max(1, min(int(match.group(1)), 10))
        return count, match.group(2).strip()
    return 5, raw.strip()


def _print_sources(chunks: list[dict]) -> None:
    """Display retrieved source chunks underneath a `/notes` response."""
    if not chunks:
        return
    print("\nSources used:")
    for idx, chunk in enumerate(chunks, start=1):
        snippet = chunk["text"]
        if len(snippet) > 180:
            snippet = snippet[:177].rstrip() + "..."
        print(
            f"  [{idx}] {chunk['source']} (chunk {chunk['chunk_index']}, "
            f"similarity={chunk['score']:.3f})\n      \"{snippet}\""
        )


def _ensure_notes_index(index: NotesIndex | None) -> NotesIndex | None:
    """Lazily build the notes index on the first `/notes` call."""
    if index is not None and index.chunks:
        return index
    new_index = NotesIndex()
    try:
        print(f"Indexing notes from '{NOTES_DIR.name}/' (cached embeddings are reused)...")
        stats = new_index.build_from_directory(NOTES_DIR)
        print(
            f"Indexed {stats['files']} file(s), {stats['total_chunks']} chunk(s) "
            f"(cache hits: {stats['cache_hits']}, newly embedded: {stats['newly_embedded']})."
        )
        return new_index
    except StudyBuddyLLMError as exc:
        print(f"Sorry, could not index your notes right now. {exc}")
        return None


def main() -> None:
    print("=" * 60)
    print("  StudyBuddy: AI Study Assistant & Chatbot (CLI)")
    print("=" * 60)
    subject = input("Pick a focus subject (e.g. DBMS, Python, OS) or press Enter: ").strip()
    conversation = Conversation(max_messages=DEFAULT_MAX_HISTORY, subject=subject or None)
    notes_index: NotesIndex | None = None

    if conversation.subject:
        print(f"Focus subject set to: {conversation.subject}")
    print("Note: Responses are AI-generated and may be inaccurate.")
    print("Type /help for commands, or 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! Happy studying!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            print("Goodbye! Happy studying!")
            break

        if user_input == "/help":
            print(f"\n{HELP_TEXT}\n")
            continue

        if user_input == "/clear":
            conversation.clear()
            print("Conversation history cleared (system prompt kept intact).\n")
            continue

        if user_input == "/status":
            sources = ", ".join(notes_index.sources) if notes_index and notes_index.chunks else "not indexed yet"
            print(
                f"\nSubject: {conversation.subject or 'General'}\n"
                f"Messages in memory: {conversation.message_count}/{conversation.max_messages} "
                f"(+1 pinned system prompt)\n"
                f"Notes loaded: {sources}\n"
            )
            continue

        if user_input.startswith("/subject"):
            new_subject = user_input[len("/subject") :].strip()
            if not new_subject or new_subject.lower() in {"none", "general", "clear"}:
                conversation.set_subject(None)
                print("Focus subject cleared (General study mode).\n")
            else:
                conversation.set_subject(new_subject)
                print(f"Focus subject updated to: {new_subject}\n")
            continue

        if user_input.startswith("/save"):
            filename = user_input[len("/save") :].strip() or None
            path = conversation.save(filename)
            print(f"Conversation saved to: {path}\n")
            continue

        if user_input.startswith("/load"):
            filename = user_input[len("/load") :].strip()
            if not filename:
                print("Usage: /load <filename.json>\n")
                continue
            try:
                conversation = Conversation.load(filename)
                print(
                    f"Loaded conversation ({conversation.message_count} messages, "
                    f"subject: {conversation.subject or 'General'}).\n"
                )
            except Exception as exc:
                print(f"Could not load conversation: {exc}\n")
            continue

        if user_input.startswith("/notes"):
            question = user_input[len("/notes") :].strip()
            if not question:
                print("Usage: /notes <your question about your study notes>\n")
                continue
            check = check_input(question)
            if not check.allowed:
                print(f"\nStudyBuddy:\n{check.message}\n")
                continue
            notes_index = _ensure_notes_index(notes_index)
            if not notes_index or not notes_index.chunks:
                print("No study note chunks are available in notes/ yet.\n")
                continue
            try:
                top_chunks = notes_index.retrieve(question, top_k=3)
            except StudyBuddyLLMError as exc:
                print(f"Sorry, retrieval failed. {exc}\n")
                continue
            prompt = rag_prompt(question, top_chunks)
            reply = ask_llm(prompt, system_instruction=conversation.system_prompt)
            conversation.add_message("user", f"[Notes Q] {question}")
            conversation.add_message("assistant", reply)
            print(f"\nStudyBuddy:\n{reply}")
            _print_sources(top_chunks)
            print()
            continue

        if user_input.startswith("/explain"):
            topic = user_input[len("/explain") :].strip()
            if not topic:
                print("Usage: /explain <topic>\n")
                continue
            check = check_input(topic)
            if not check.allowed:
                print(f"\nStudyBuddy:\n{check.message}\n")
                continue
            conversation.add_message("user", explain_concept(topic))
            reply = ask_llm(conversation.get_messages())
            conversation.add_message("assistant", reply)
            print(f"\nStudyBuddy:\n{reply}\n")
            continue

        if user_input.startswith("/quiz"):
            raw_args = user_input[len("/quiz") :].strip()
            if not raw_args:
                print("Usage: /quiz [num_questions] <topic>\n")
                continue
            num_q, topic = _parse_quiz_args(raw_args)
            check = check_input(topic)
            if not check.allowed:
                print(f"\nStudyBuddy:\n{check.message}\n")
                continue
            conversation.add_message("user", quiz_me(topic, num_questions=num_q))
            reply = ask_llm(conversation.get_messages())
            conversation.add_message("assistant", reply)
            print(f"\nStudyBuddy:\n{reply}\n")
            continue

        # Standard multi-turn chat
        check = check_input(user_input)
        if not check.allowed:
            print(f"\nStudyBuddy:\n{check.message}\n")
            continue

        conversation.add_message("user", user_input)
        reply = ask_llm(conversation.get_messages())
        conversation.add_message("assistant", reply)
        print(f"\nStudyBuddy:\n{reply}\n")


if __name__ == "__main__":
    main()
