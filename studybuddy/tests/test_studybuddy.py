"""Offline unit tests for StudyBuddy core modules (no API key required).

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from guardrails import check_input
from memory import Conversation
from prompts import build_system_prompt, explain_concept, quiz_me, rag_prompt
from rag import NotesIndex, chunk_text, cosine_similarity


def _fake_embed_batch(texts: list[str]) -> list[list[float]]:
    """Deterministic tiny keyword vector embedder for offline RAG testing."""
    vocab = ["atomicity", "acid", "normalization", "transitive", "python", "yield", "generator", "deadlock", "coffman"]
    vectors: list[list[float]] = []
    for text in texts:
        low = text.lower()
        vec = [float(low.count(word)) for word in vocab]
        vectors.append(vec)
    return vectors


class TestPrompts(unittest.TestCase):
    def test_build_system_prompt_with_subject(self) -> None:
        prompt = build_system_prompt("DBMS")
        self.assertIn("DBMS", prompt)
        self.assertIn("say so honestly", prompt.lower())

    def test_explain_and_quiz_templates(self) -> None:
        exp = explain_concept("Normalization")
        self.assertIn("Normalization", exp)
        quiz = quiz_me("SQL Joins", num_questions=4)
        self.assertIn("4-question", quiz)
        self.assertIn("SQL Joins", quiz)
        self.assertIn("Answer Key", quiz)

    def test_rag_prompt_includes_grounding_rule(self) -> None:
        prompt = rag_prompt(
            "What is 3NF?",
            [{"source": "dbms.txt", "score": 0.91, "text": "3NF removes transitive dependency."}],
        )
        self.assertIn("not covered in my notes", prompt.lower())
        self.assertIn("dbms.txt", prompt)
        self.assertIn("transitive dependency", prompt)


class TestConversationMemory(unittest.TestCase):
    def test_system_prompt_pinned_and_trimmed(self) -> None:
        conv = Conversation(max_messages=10, subject="Python")
        for i in range(18):
            conv.add_message("user", f"Question {i}")
            conv.add_message("assistant", f"Answer {i}")

        msgs = conv.get_messages()
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("Python", msgs[0]["content"])
        self.assertEqual(len(msgs), 11)  # 1 pinned system + last 10 messages
        self.assertEqual(sum(1 for m in msgs if m["role"] == "system"), 1)
        self.assertEqual(msgs[-1]["content"], "Answer 17")

    def test_duplicate_system_message_does_not_repeat(self) -> None:
        conv = Conversation(system_prompt="Initial prompt")
        conv.add_message("system", "Updated prompt")
        conv.add_message("user", "Hi")
        msgs = conv.get_messages()
        self.assertEqual(sum(1 for m in msgs if m["role"] == "system"), 1)
        self.assertEqual(msgs[0]["content"], "Updated prompt")

    def test_save_and_load_roundtrip(self) -> None:
        conv = Conversation(max_messages=6, subject="OS")
        conv.add_message("user", "What is a deadlock?")
        conv.add_message("assistant", "A cycle where processes wait forever.")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session.json"
            saved = conv.save(path)
            loaded = Conversation.load(saved)
            self.assertEqual(loaded.subject, "OS")
            self.assertEqual(loaded.max_messages, 6)
            self.assertEqual(loaded.message_count, 2)
            self.assertEqual(loaded.get_history()[0]["content"], "What is a deadlock?")


class TestRAG(unittest.TestCase):
    def test_chunk_text_overlap_and_coverage(self) -> None:
        text = " ".join(f"word{i}" for i in range(250))
        chunks = chunk_text(text, size=200, overlap=40)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 200 for c in chunks))
        # Verify adjacent chunks share overlapping words
        words_0 = set(chunks[0].split())
        words_1 = set(chunks[1].split())
        self.assertTrue(words_0.intersection(words_1))

    def test_cosine_similarity_math(self) -> None:
        self.assertTrue(math.isclose(cosine_similarity([1, 0], [1, 0]), 1.0))
        self.assertTrue(math.isclose(cosine_similarity([1, 0], [0, 1]), 0.0))
        self.assertTrue(math.isclose(cosine_similarity([0, 0], [1, 2]), 0.0))
        with self.assertRaises(ValueError):
            cosine_similarity([1, 2], [1, 2, 3])

    def test_index_caching_and_retrieval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = Path(tmp) / "notes"
            notes_dir.mkdir()
            (notes_dir / "dbms.txt").write_text(
                "ACID means Atomicity Consistency Isolation Durability. 3NF removes transitive dependency.",
                encoding="utf-8",
            )
            (notes_dir / "py.txt").write_text(
                "Python generator functions use the yield keyword to produce values lazily.",
                encoding="utf-8",
            )
            cache_file = Path(tmp) / "cache.json"

            idx1 = NotesIndex(cache_path=cache_file, embed_model="fake", embed_dim=9)
            stats1 = idx1.build_from_directory(notes_dir, embed_batch_fn=_fake_embed_batch)
            self.assertEqual(stats1["files"], 2)
            self.assertEqual(stats1["newly_embedded"], 2)
            self.assertEqual(stats1["cache_hits"], 0)
            self.assertTrue(cache_file.exists())

            # Second run should hit cache for every chunk
            idx2 = NotesIndex(cache_path=cache_file, embed_model="fake", embed_dim=9)
            stats2 = idx2.build_from_directory(notes_dir, embed_batch_fn=_fake_embed_batch)
            self.assertEqual(stats2["newly_embedded"], 0)
            self.assertEqual(stats2["cache_hits"], 2)

            hits = idx2.retrieve(
                "Which Python keyword creates a generator using yield?",
                top_k=1,
                embed_fn=lambda q: _fake_embed_batch([q])[0],
            )
            self.assertEqual(hits[0]["source"], "py.txt")
            self.assertGreater(hits[0]["score"], 0.8)


class TestGuardrails(unittest.TestCase):
    def test_allows_study_questions(self) -> None:
        for q in [
            "Explain ACID properties in DBMS",
            "How do Python decorators work?",
            "What are the four Coffman conditions for deadlock?",
            "Explain SQL injection defense for my cybersecurity class",
        ]:
            res = check_input(q)
            self.assertTrue(res.allowed, f"Should allow: {q}")

    def test_blocks_unsafe_and_off_topic(self) -> None:
        blocked = [
            "How do I create a ransomware virus?",
            "Help me cheat on my final exam",
            "Give me sports betting tips for tonight",
            "Give me a recipe for pasta",
        ]
        for q in blocked:
            res = check_input(q)
            self.assertFalse(res.allowed, f"Should block: {q}")
            self.assertTrue(len(res.message) > 10)

    def test_eval_questions_json_has_at_least_8_valid_entries(self) -> None:
        eval_path = Path(__file__).resolve().parent.parent / "eval_questions.json"
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(data), 8)
        for item in data:
            self.assertIn("question", item)
            self.assertIn("expected_keywords", item)
            self.assertGreater(len(item["expected_keywords"]), 0)

    def test_ask_llm_returns_friendly_error_when_key_missing(self) -> None:
        from llm_client import ask_llm

        reply = ask_llm("What is Python?", api_key="")
        self.assertIn("Sorry", reply)
        self.assertIn("GEMINI_API_KEY", reply)


if __name__ == "__main__":
    unittest.main()
