"""Week 4 Deliverable: Streamlit Chat UI for StudyBuddy.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import streamlit as st

from config import DEFAULT_MAX_HISTORY, FEEDBACK_LOG_PATH, NOTES_DIR, get_api_key
from guardrails import check_input
from llm_client import StudyBuddyLLMError, ask_llm
from memory import Conversation
from prompts import explain_concept, quiz_me, rag_prompt
from rag import NotesIndex


def _log_feedback(question: str, answer: str, mode: str, rating: str) -> None:
    """Append thumbs-up / thumbs-down feedback to a JSONL file (Week 4 stretch)."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "rating": rating,
        "question": question,
        "answer_preview": answer[:400],
    }
    with FEEDBACK_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _init_session_state() -> None:
    if "conversation" not in st.session_state:
        st.session_state.conversation = Conversation(max_messages=DEFAULT_MAX_HISTORY)
    if "ui_messages" not in st.session_state:
        # Each item: {"role", "content", "mode", "sources", "question"}
        st.session_state.ui_messages = []
    if "notes_index" not in st.session_state:
        st.session_state.notes_index = NotesIndex()
    if "notes_loaded_from_disk" not in st.session_state:
        st.session_state.notes_loaded_from_disk = False
    if "uploaded_names" not in st.session_state:
        st.session_state.uploaded_names = set()
    if "feedback_given" not in st.session_state:
        st.session_state.feedback_given = {}


def _index_disk_notes() -> str | None:
    """Index built-in .txt notes from notes/ using cached embeddings."""
    try:
        stats = st.session_state.notes_index.build_from_directory(NOTES_DIR)
        st.session_state.notes_loaded_from_disk = True
        return (
            f"Indexed {stats['files']} note file(s), {stats['total_chunks']} chunks "
            f"(cache hits: {stats['cache_hits']}, new: {stats['newly_embedded']})."
        )
    except StudyBuddyLLMError as exc:
        st.error(f"Could not index notes/: {exc}")
        return None


def _parse_quiz_input(text: str, default_n: int) -> tuple[int, str]:
    match = re.match(r"^(\d+)\s+(.+)$", text.strip())
    if match:
        return max(1, min(int(match.group(1)), 10)), match.group(2).strip()
    return default_n, text.strip()


def _render_sidebar() -> tuple[str, int, bool]:
    with st.sidebar:
        st.title("StudyBuddy Settings")

        if not get_api_key():
            st.warning(
                "Missing `GEMINI_API_KEY`. Copy `.env.example` to `.env`, add your free "
                "Google AI Studio key, and restart Streamlit."
            )

        subject_choice = st.selectbox(
            "Focus Subject",
            ["General", "DBMS", "Python", "Operating Systems", "Custom..."],
        )
        selected_subject: str | None = None
        if subject_choice == "Custom...":
            custom = st.text_input("Enter subject name", placeholder="e.g. Computer Networks")
            selected_subject = custom.strip() or None
        elif subject_choice != "General":
            selected_subject = subject_choice

        if selected_subject != st.session_state.conversation.subject:
            st.session_state.conversation.set_subject(selected_subject)

        mode = st.radio(
            "Answer Mode",
            ["Chat", "Explain", "Quiz", "Notes (RAG)"],
            help="Or type /explain, /quiz, or /notes directly inside the chat box.",
        )

        quiz_count = 5
        if mode == "Quiz":
            quiz_count = st.slider("Number of quiz questions", min_value=3, max_value=10, value=5)

        use_llm_guardrail = st.checkbox(
            "Strict LLM topic guardrail",
            value=False,
            help="Runs an extra yes/no LLM check for borderline off-topic questions (uses +1 API call).",
        )

        st.divider()
        st.subheader("Study Notes (RAG)")
        if st.button("Load / Refresh notes/ folder", use_container_width=True):
            with st.spinner("Chunking and embedding notes..."):
                summary = _index_disk_notes()
                if summary:
                    st.success(summary)

        uploaded_files = st.file_uploader(
            "Upload your own .txt notes",
            type=["txt"],
            accept_multiple_files=True,
            help="Uploaded files are chunked and embedded right into this session.",
        )
        if uploaded_files:
            for uploaded in uploaded_files:
                file_bytes = uploaded.getvalue()
                file_sig = f"{uploaded.name}:{len(file_bytes)}"
                if file_sig in st.session_state.uploaded_names:
                    continue
                try:
                    text = file_bytes.decode("utf-8", errors="ignore")
                    with st.spinner(f"Indexing {uploaded.name}..."):
                        stats = st.session_state.notes_index.add_note(uploaded.name, text)
                    st.session_state.uploaded_names.add(file_sig)
                    st.success(
                        f"Added **{uploaded.name}** ({stats['chunks']} chunks, "
                        f"{stats['newly_embedded']} new embeddings)."
                    )
                except StudyBuddyLLMError as exc:
                    st.error(f"Failed to index {uploaded.name}: {exc}")

        indexed_sources = st.session_state.notes_index.sources
        if indexed_sources:
            st.caption(
                f"Indexed ({len(st.session_state.notes_index.chunks)} chunks): "
                + ", ".join(indexed_sources)
            )
        else:
            st.caption("No notes indexed yet. Click above or upload a `.txt` file.")

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.conversation.clear()
                st.session_state.ui_messages = []
                st.session_state.feedback_given = {}
                st.rerun()
        with col2:
            chat_json = json.dumps(
                st.session_state.conversation.to_dict(), indent=2, ensure_ascii=False
            )
            st.download_button(
                "Save JSON",
                data=chat_json,
                file_name="studybuddy_chat.json",
                mime="application/json",
                use_container_width=True,
            )

        st.caption(
            f"Memory window: {st.session_state.conversation.message_count}/"
            f"{st.session_state.conversation.max_messages} recent messages "
            "(system prompt pinned)."
        )

    return mode, quiz_count, use_llm_guardrail


def _handle_user_prompt(
    raw_input: str,
    selected_mode: str,
    quiz_count: int,
    use_llm_guardrail: bool,
) -> tuple[str, str, list[dict]]:
    """Route a user prompt through guardrails, templates, memory, or RAG."""
    active_mode = selected_mode
    payload = raw_input.strip()

    # Support slash commands inside the Streamlit chat box too
    if payload.startswith("/explain "):
        active_mode = "Explain"
        payload = payload[len("/explain ") :].strip()
    elif payload.startswith("/quiz "):
        active_mode = "Quiz"
        payload = payload[len("/quiz ") :].strip()
    elif payload.startswith("/notes "):
        active_mode = "Notes (RAG)"
        payload = payload[len("/notes ") :].strip()

    guard = check_input(
        payload,
        use_llm_classifier=use_llm_guardrail,
        ask_fn=lambda p: ask_llm(p, temperature=0.0),
    )
    if not guard.allowed:
        return active_mode, guard.message, []

    conv: Conversation = st.session_state.conversation

    if active_mode == "Notes (RAG)":
        if not st.session_state.notes_index.chunks and not st.session_state.notes_loaded_from_disk:
            _index_disk_notes()
        if not st.session_state.notes_index.chunks:
            return (
                active_mode,
                "No study notes are indexed yet. Upload a `.txt` file or click "
                "'Load / Refresh notes/ folder' in the sidebar first.",
                [],
            )
        try:
            chunks = st.session_state.notes_index.retrieve(payload, top_k=3)
        except StudyBuddyLLMError as exc:
            return active_mode, f"Sorry, could not retrieve from notes. {exc}", []
        prompt = rag_prompt(payload, chunks)
        reply = ask_llm(prompt, system_instruction=conv.system_prompt)
        conv.add_message("user", f"[Notes Q] {payload}")
        conv.add_message("assistant", reply)
        return active_mode, reply, chunks

    if active_mode == "Explain":
        prompt = explain_concept(payload)
        conv.add_message("user", prompt)
        reply = ask_llm(conv.get_messages())
        conv.add_message("assistant", reply)
        return active_mode, reply, []

    if active_mode == "Quiz":
        count, topic = _parse_quiz_input(payload, quiz_count)
        prompt = quiz_me(topic, num_questions=count)
        conv.add_message("user", prompt)
        reply = ask_llm(conv.get_messages())
        conv.add_message("assistant", reply)
        return active_mode, reply, []

    # Default multi-turn Chat mode
    conv.add_message("user", payload)
    reply = ask_llm(conv.get_messages())
    conv.add_message("assistant", reply)
    return active_mode, reply, []


def main() -> None:
    st.set_page_config(
        page_title="StudyBuddy - AI Study Assistant",
        page_icon="📚",
        layout="centered",
    )
    _init_session_state()

    mode, quiz_count, use_llm_guardrail = _render_sidebar()

    st.title("📚 StudyBuddy")
    st.caption(
        "Your friendly AI study assistant — chat with memory, get explanations, "
        "take quick quizzes, and ask questions grounded in your own notes."
    )
    st.info(
        "**Disclaimer:** Answers are AI-generated and may be inaccurate, especially "
        "outside your loaded study notes. Always double-check important facts with your textbook or lecture material."
    )

    # Render message history
    for idx, msg in enumerate(st.session_state.ui_messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("mode"):
                st.caption(f"Mode: {msg['mode']}")
            st.markdown(msg["content"])

            sources = msg.get("sources") or []
            if sources:
                with st.expander(f"Sources used ({len(sources)} chunks)"):
                    for s_idx, chunk in enumerate(sources, start=1):
                        st.markdown(
                            f"**{s_idx}. `{chunk['source']}`** "
                            f"(chunk {chunk['chunk_index']}, similarity `{chunk['score']:.3f}`)"
                        )
                        st.caption(chunk["text"])

            if msg["role"] == "assistant":
                given = st.session_state.feedback_given.get(idx)
                fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 8])
                with fb_col1:
                    if st.button("👍", key=f"up_{idx}", disabled=given is not None, help="Helpful"):
                        _log_feedback(msg.get("question", ""), msg["content"], msg.get("mode", "Chat"), "up")
                        st.session_state.feedback_given[idx] = "up"
                        st.rerun()
                with fb_col2:
                    if st.button("👎", key=f"down_{idx}", disabled=given is not None, help="Needs improvement"):
                        _log_feedback(msg.get("question", ""), msg["content"], msg.get("mode", "Chat"), "down")
                        st.session_state.feedback_given[idx] = "down"
                        st.rerun()
                with fb_col3:
                    if given:
                        st.caption(f"Feedback logged ({'👍' if given == 'up' else '👎'}) — thank you!")

    placeholder_map = {
        "Chat": "Ask any study question (or use /explain, /quiz, /notes)...",
        "Explain": "Enter a topic to explain (e.g. Database Normalization)...",
        "Quiz": "Enter a topic for a practice quiz (e.g. Python decorators)...",
        "Notes (RAG)": "Ask a question answered by your uploaded notes...",
    }
    user_prompt = st.chat_input(placeholder_map.get(mode, "Ask StudyBuddy..."))

    if user_prompt:
        st.session_state.ui_messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                used_mode, reply, sources = _handle_user_prompt(
                    user_prompt,
                    selected_mode=mode,
                    quiz_count=quiz_count,
                    use_llm_guardrail=use_llm_guardrail,
                )
            st.caption(f"Mode: {used_mode}")
            st.markdown(reply)
            if sources:
                with st.expander(f"Sources used ({len(sources)} chunks)"):
                    for s_idx, chunk in enumerate(sources, start=1):
                        st.markdown(
                            f"**{s_idx}. `{chunk['source']}`** "
                            f"(chunk {chunk['chunk_index']}, similarity `{chunk['score']:.3f}`)"
                        )
                        st.caption(chunk["text"])

        st.session_state.ui_messages.append(
            {
                "role": "assistant",
                "content": reply,
                "mode": used_mode,
                "sources": sources,
                "question": user_prompt,
            }
        )
        st.rerun()


if __name__ == "__main__":
    main()
