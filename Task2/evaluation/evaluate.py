"""Evaluate retrieval or end-to-end answers on the MultiHop-RAG question set."""

from __future__ import annotations

import argparse
import ast
import csv
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import config
from core.ingestion import load_questions
from main import build_system, run_investigation


def normalise(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()


def parse_evidence_item(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    if isinstance(item, str):
        try:
            parsed = ast.literal_eval(item)
            return parsed if isinstance(parsed, dict) else {"text": item}
        except (ValueError, SyntaxError):
            return {"text": item}
    return {}


def expected_document_ids(question: dict[str, Any], documents: list[dict[str, Any]]) -> set[str]:
    expected: set[str] = set()
    for raw_item in question.get("evidence_list", []):
        evidence = parse_evidence_item(raw_item)
        title = normalise(evidence.get("title"))
        url = str(evidence.get("url") or "").strip().casefold()
        source = normalise(evidence.get("source"))

        for document in documents:
            metadata = document.get("metadata", {})
            doc_title = normalise(document.get("title"))
            doc_url = str(metadata.get("url") or "").strip().casefold()
            doc_source = normalise(metadata.get("source"))
            if (title and title == doc_title) or (url and url == doc_url):
                expected.add(str(document["doc_id"]))
            elif not title and not url and source and source == doc_source:
                expected.add(str(document["doc_id"]))
    return expected


def token_f1(prediction: str, reference: str) -> float:
    predicted = normalise(prediction).split()
    expected = normalise(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)

    from collections import Counter

    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if not overlap:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def retrieval_evaluation(
    questions: list[dict[str, Any]],
    documents: list[dict[str, Any]],
    retriever,
    top_k: int,
) -> list[dict[str, Any]]:
    rows = []
    for index, question in enumerate(questions, start=1):
        expected = expected_document_ids(question, documents)
        hits = retriever.search(question["question"], top_k=top_k)
        retrieved = list(dict.fromkeys(str(hit["doc_id"]) for hit in hits))
        matched = expected.intersection(retrieved)
        recall = len(matched) / len(expected) if expected else ""
        rows.append({
            "question_id": question["question_id"],
            "question_type": question.get("question_type", ""),
            "question": question["question"],
            "expected_documents": len(expected),
            "retrieved_documents": len(retrieved),
            "matched_documents": len(matched),
            "document_recall": recall,
            "all_expected_found": bool(expected) and expected.issubset(set(retrieved)),
            "is_null_query": not bool(question.get("evidence_list")),
            "expected_ids": ";".join(sorted(expected)),
            "retrieved_ids": ";".join(retrieved),
        })
        if index % 100 == 0:
            print(f"Processed {index}/{len(questions)} retrieval questions")
    return rows


def answer_evaluation(
    questions: list[dict[str, Any]],
    system: dict[str, Any],
    delay: float,
) -> list[dict[str, Any]]:
    rows = []
    for index, question in enumerate(questions, start=1):
        print(f"[{index}/{len(questions)}] {question['question_id']} · {question['question'][:90]}")
        started = time.perf_counter()
        result = run_investigation(question["question"], system)
        elapsed = time.perf_counter() - started
        reference = question.get("answer", "")
        prediction = result.get("answer", "")
        rows.append({
            "question_id": question["question_id"],
            "question_type": question.get("question_type", ""),
            "question": question["question"],
            "reference_answer": reference,
            "predicted_answer": prediction,
            "exact_match": normalise(prediction) == normalise(reference),
            "token_f1": round(token_f1(prediction, reference), 4),
            "cited_documents": ";".join(result.get("citations", [])),
            "tool_calls": result.get("tool_calls", 0),
            "steps": result.get("steps", 0),
            "latency_seconds": round(elapsed, 2),
            "warning": result.get("warning") or "",
        })
        if index < len(questions) and delay > 0:
            time.sleep(delay)
    return rows


def save_rows(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No evaluation rows were produced.")
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("retrieval", "answers"), default="retrieval")
    parser.add_argument("--limit", type=int, default=100, help="Number of questions; use 0 for all")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--delay", type=float, default=2.0, help="Pause between Gemini requests in answer mode")
    parser.add_argument("--output", type=Path, help="Optional CSV output path")
    args = parser.parse_args()

    if args.limit < 0 or args.offset < 0 or args.top_k < 1:
        parser.error("limit and offset must be non-negative; top-k must be positive.")

    all_questions = load_questions()
    selected = all_questions[args.offset:]
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        parser.error("No questions selected. Check --offset and --limit.")

    print(f"Loading system for {args.mode} evaluation ({len(selected)} questions)...")
    system = build_system()

    if args.mode == "retrieval":
        rows = retrieval_evaluation(
            selected,
            system["documents"],
            system["retriever"],
            args.top_k,
        )
        answerable = [row for row in rows if row["expected_documents"]]
        mean_recall = (
            sum(float(row["document_recall"]) for row in answerable) / len(answerable)
            if answerable else 0.0
        )
        complete = sum(bool(row["all_expected_found"]) for row in answerable)
        print(f"\nAnswerable questions: {len(answerable)}")
        print(f"Mean evidence-document recall@{args.top_k}: {mean_recall:.3f}")
        print(f"All expected documents retrieved: {complete}/{len(answerable)}")
    else:
        rows = answer_evaluation(selected, system, args.delay)
        exact = sum(bool(row["exact_match"]) for row in rows) / len(rows)
        mean_f1 = sum(float(row["token_f1"]) for row in rows) / len(rows)
        print(f"\nExact match: {exact:.3f}")
        print(f"Mean token F1: {mean_f1:.3f}")
        print("Review the CSV manually: lexical metrics do not establish factual correctness.")

    default_name = f"{args.mode}_{args.offset}_{len(selected)}.csv"
    output_path = args.output or (config.RESULTS_DIR / default_name)
    save_rows(rows, output_path)
    print(f"Saved: {output_path.resolve()}")


if __name__ == "__main__":
    main()
