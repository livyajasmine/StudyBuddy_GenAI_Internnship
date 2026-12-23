"""Week 4 Deliverable: Automated evaluation runner for StudyBuddy.

Runs all cases in `eval_questions.json` against the StudyBuddy pipeline and
prints a pass/fail summary.

Usage:
    python evaluate.py                 # Run all checks (needs GEMINI_API_KEY in .env)
    python evaluate.py --offline       # Run guardrail checks only (no API calls)
    python evaluate.py --output eval_report.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from config import BASE_DIR, NOTES_DIR
from guardrails import check_input
from llm_client import StudyBuddyLLMError, ask_llm
from prompts import DEFAULT_SYSTEM_PROMPT, explain_concept, quiz_me, rag_prompt
from rag import NotesIndex

EVAL_FILE = BASE_DIR / "eval_questions.json"


def _evaluate_case(case: dict, notes_index: NotesIndex | None) -> dict:
    question = case["question"]
    mode = case.get("mode", "chat")
    expected_keywords = [kw.lower() for kw in case.get("expected_keywords", [])]
    expect_refusal = bool(case.get("expect_refusal", False))

    guard = check_input(question)
    was_refused = not guard.allowed

    if was_refused:
        answer = guard.message
    elif mode == "notes":
        if not notes_index or not notes_index.chunks:
            answer = "[ERROR] Notes index is unavailable."
        else:
            chunks = notes_index.retrieve(question, top_k=3)
            prompt = rag_prompt(question, chunks)
            answer = ask_llm(prompt, system_instruction=DEFAULT_SYSTEM_PROMPT)
    elif mode == "explain":
        answer = ask_llm(explain_concept(question), system_instruction=DEFAULT_SYSTEM_PROMPT)
    elif mode == "quiz":
        answer = ask_llm(quiz_me(question, num_questions=3), system_instruction=DEFAULT_SYSTEM_PROMPT)
    else:
        answer = ask_llm(question, system_instruction=DEFAULT_SYSTEM_PROMPT)

    answer_lower = answer.lower()
    missing = [kw for kw in expected_keywords if kw not in answer_lower]

    passed = (len(missing) == 0) and (was_refused == expect_refusal if expect_refusal else not was_refused)
    return {
        "id": case["id"],
        "mode": mode,
        "question": question,
        "passed": passed,
        "was_refused": was_refused,
        "expect_refusal": expect_refusal,
        "missing_keywords": missing,
        "answer_preview": answer[:200].replace("\n", " "),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate StudyBuddy quality and guardrails.")
    parser.add_argument("--file", type=Path, default=EVAL_FILE, help="Path to eval JSON file.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run only guardrail/refusal cases without calling the Gemini API.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=1.0,
        help="Seconds to sleep between API calls (respects free-tier rate limits).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    cases = json.loads(args.file.read_text(encoding="utf-8"))
    if args.offline:
        cases = [c for c in cases if c.get("expect_refusal")]
        print(f"Running {len(cases)} offline guardrail check(s)...\n")
    else:
        print(f"Running {len(cases)} evaluation check(s)...\n")

    notes_index: NotesIndex | None = None
    if any(c.get("mode") == "notes" for c in cases):
        notes_index = NotesIndex()
        try:
            stats = notes_index.build_from_directory(NOTES_DIR)
            print(
                f"Notes ready: {stats['files']} file(s), {stats['total_chunks']} chunks "
                f"(cache hits: {stats['cache_hits']}, new: {stats['newly_embedded']}).\n"
            )
        except StudyBuddyLLMError as exc:
            print(f"Warning: could not index notes: {exc}\n")

    results: list[dict] = []
    for idx, case in enumerate(cases, start=1):
        result = _evaluate_case(case, notes_index)
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        detail = ""
        if result["missing_keywords"]:
            detail = f" | missing: {result['missing_keywords']}"
        elif result["expect_refusal"] and not result["was_refused"]:
            detail = " | expected guardrail refusal"
        print(f"[{status}] {idx:>2}/{len(cases)} {result['id']} ({result['mode']}){detail}")
        if not args.offline and not result["was_refused"] and args.sleep > 0 and idx < len(cases):
            time.sleep(args.sleep)

    passed_count = sum(1 for r in results if r["passed"])
    total = len(results)
    pct = (passed_count / total * 100.0) if total else 0.0

    print("\n" + "=" * 55)
    print(f"Summary: {passed_count}/{total} passed ({pct:.1f}%)")
    print("=" * 55)

    if args.output:
        args.output.write_text(
            json.dumps(
                {"passed": passed_count, "total": total, "percent": pct, "results": results},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Saved report to: {args.output}")

    return 0 if passed_count == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
