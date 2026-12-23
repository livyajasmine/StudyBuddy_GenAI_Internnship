# StudyBuddy: AI Study Assistant & Chatbot

A complete 4-week **SkillMe Generative AI Internship** project built with Python, the **Google Gemini API** (`google-genai`), pure-Python **RAG** (overlapping chunking + cached embeddings + manual cosine similarity), guardrails, automated evaluation, and a **Streamlit** chat UI.

> **Author:** Livya Jasmine A · **Domain:** Generative AI

---

## Features Across All 4 Weeks

| Week | Milestone | Where to Find It |
| --- | --- | --- |
| **Week 1** | `ask_llm(prompt)` wrapper, `.env` key handling, friendly `try/except` errors, subject picker stretch goal, terminal chat loop | [`week1_basic.py`](week1_basic.py), [`llm_client.py`](llm_client.py), [`config.py`](config.py) |
| **Week 2** | Reusable `prompts.py` system prompt + `/explain` and `/quiz` templates, `Conversation` memory class with pinned system prompt, 10-message trimming, `/save` & `/load` JSON stretch goal | [`prompts.py`](prompts.py), [`memory.py`](memory.py), [`cli.py`](cli.py) |
| **Week 3** | Overlapping `chunk_text()`, `gemini-embedding-001` embeddings with SHA-256 JSON cache, hand-written `cosine_similarity()`, `retrieve()`, `/notes <question>` with source citations stretch goal | [`rag.py`](rag.py), [`notes/`](notes/) |
| **Week 4** | Streamlit chat UI (`st.chat_message`, `st.chat_input`, `st.session_state`), live `.txt` notes uploader, two-layer guardrails, AI disclaimer banner, 👍/👎 feedback log stretch goal, 12-case evaluation suite | [`app.py`](app.py), [`guardrails.py`](guardrails.py), [`eval_questions.json`](eval_questions.json), [`evaluate.py`](evaluate.py) |

---

## Project Structure

```text
studybuddy/
├── .env.example          # Safe template (copy to .env — never commit .env!)
├── .gitignore            # Protects .env, cache/, saved_chats/, feedback.jsonl
├── requirements.txt      # Dependencies (google-genai, python-dotenv, streamlit)
├── config.py             # Loads .env safely with python-dotenv
├── prompts.py            # System prompt + explain, quiz, RAG, guardrail templates
├── llm_client.py         # Gemini chat & embedding wrapper with friendly error handling
├── memory.py             # Conversation class (pinned system prompt, trimming, save/load)
├── rag.py                # chunk_text, SHA-256 cache, manual cosine_similarity, retrieve
├── guardrails.py         # Keyword/pattern safety + off-topic filter (+ optional LLM check)
├── week1_basic.py        # Minimal standalone Week 1 single-turn terminal chatbot
├── cli.py                # Full terminal chatbot (Weeks 1–4 commands)
├── app.py                # Streamlit chat UI (Week 4)
├── eval_questions.json   # 12 evaluation test cases (notes, general, guardrails)
├── evaluate.py           # Automated pass/fail evaluator
├── notes/                # Sample college study notes (.txt)
│   ├── dbms_notes.txt
│   ├── python_notes.txt
│   └── os_notes.txt
└── tests/
    └── test_studybuddy.py  # Offline unit tests (no API key needed)
```

---

## Setup Instructions

### 1. Get a free Gemini API key
1. Open [Google AI Studio](https://aistudio.google.com/apikey).
2. Sign in with your Google account and click **Create API key**.
3. Copy the key (keep it private — never paste it into code or GitHub!).

### 2. Install dependencies
From inside the `studybuddy` folder:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure `.env`
Copy `.env.example` to `.env` and add your real key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_actual_key_here
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_EMBED_MODEL=gemini-embedding-001
MAX_HISTORY_MESSAGES=10
```

> **Security check:** `.env` is already listed in `.gitignore`. Before your first `git commit`, run `git status` and confirm `.env` does **not** appear under staged or tracked files.

---

## How to Run

### Week 1: Minimal Terminal Chatbot
```bash
python week1_basic.py
```
Pick an optional focus subject, ask questions one at a time, and type `quit` to exit.

### Weeks 2–4: Full Terminal Chatbot
```bash
python cli.py
```
Commands available inside the CLI:
- `<question>` — Chat with conversation memory (last 10 messages + pinned system prompt)
- `/explain <topic>` — Structured beginner-friendly explanation
- `/quiz [N] <topic>` — Multiple-choice practice quiz with answer key (e.g. `/quiz 3 SQL Joins`)
- `/notes <question>` — RAG answer strictly grounded in `notes/` with source chunks shown
- `/subject <name|none>` — Switch focus subject anytime
- `/save [filename]` / `/load <filename>` — Save & resume chat history as JSON
- `/clear` — Clear history while keeping the system prompt
- `/status` — Show subject, memory count, and indexed notes
- `/help` — Show all commands
- `quit` — Exit cleanly

### Week 4: Streamlit Web UI
```bash
streamlit run app.py
```
Features in the browser UI:
- Persistent chat history via `st.session_state`
- Sidebar subject picker & answer mode selector (`Chat`, `Explain`, `Quiz`, `Notes (RAG)`)
- Slash commands (`/explain`, `/quiz`, `/notes`) also work directly in the chat box
- Live `.txt` notes uploader that chunks & embeds new files into your session immediately
- Expandable **Sources used** panel underneath RAG answers
- Optional **Strict LLM topic guardrail** toggle
- Prominent AI-generated disclaimer banner
- 👍 / 👎 feedback buttons on every answer (saved to `feedback.jsonl`)
- One-click **Save JSON** download button

---

## Adding Your Own Study Notes

1. Put any `.txt` files inside the `notes/` folder (for CLI or default Streamlit loading), **or**
2. Upload `.txt` files directly in the Streamlit sidebar.

Embeddings are cached in `cache/embeddings_cache.json` keyed by `model:dimension:sha256(chunk_text)`. Re-running the app skips unchanged chunks automatically, and editing a note re-embeds only the changed chunks.

---

## Running Evaluation & Tests

### Automated evaluation (`eval_questions.json`)
```bash
# Full evaluation (12 checks: notes RAG, ungrounded refusal, general Q, explain, guardrails)
python evaluate.py

# Save JSON report too
python evaluate.py --output eval_report.json

# Offline check for guardrails only (zero API calls)
python evaluate.py --offline
```

### Offline unit tests (no API key required)
```bash
python -m unittest discover -s tests -v
```

---

## Testing Error Handling (Week 1 Check)
To verify StudyBuddy never crashes on a bad key:
- Temporarily set `GEMINI_API_KEY=bad_key_123` in `.env` (or disconnect Wi-Fi)
- Run `python week1_basic.py` and ask a question
- You should see a friendly authentication/network error message instead of a traceback.

---

## Pushing Safely to GitHub

```bash
git init
git status          # Confirm .env is NOT listed!
git add .
git commit -m "Complete StudyBuddy 4-week GenAI internship project"
```

---

## Known Limitations

- **Free-tier rate limits:** Rapid consecutive requests (especially when running `evaluate.py` or uploading many notes at once) may hit Gemini free-tier RPM/RPD limits. `evaluate.py` includes a `--sleep 1.0` delay by default.
- **Plain `.txt` notes only:** The current loader parses UTF-8 text files; PDFs, DOCX, and scanned images require adding a parser (e.g. `pypdf`).
- **Simple keyword evaluation:** `evaluate.py` checks expected keywords rather than semantic correctness (a valid synonym may be flagged as a miss).
- **Local rule-based guardrails:** Layer 1 handles common unsafe/off-topic patterns instantly with zero API cost, but subtle off-topic queries may pass unless you enable the optional **Strict LLM topic guardrail** checkbox in Streamlit.
- **Memory window:** Older turns beyond `MAX_HISTORY_MESSAGES` (default `10`) are trimmed to prevent unbounded context growth; long sessions will not remember very early messages.
- **AI accuracy:** Responses are AI-generated and may still contain mistakes or hallucinations—always verify key exam facts against official course materials.
