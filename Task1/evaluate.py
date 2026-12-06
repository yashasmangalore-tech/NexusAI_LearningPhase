"""
evaluate.py - runs the 33 benchmark questions.

  python evaluate.py retrieval
      Local and free (no Gemini calls). Tries several chunking / top-k / search-mode
      settings and prints how often the expected documents are retrieved.
      Tuning uses the DEV questions (Q01-Q18); the FINAL questions (Q19-Q33) are
      reported only for the best setting, as the dataset README recommends.

  python evaluate.py answers [--split final|dev|all] [--limit N]
      Runs the full pipeline (uses Gemini, one call per question) with the settings in
      config.py, saves results/answers_<split>.csv and prints a summary.
"""

import argparse
import csv
import time
import config
import generator
import ingest
from retriever import Retriever

DEV_LAST_ID = 18      # Q01-Q18 = development, Q19-Q33 = final

CHUNKINGS = [("recursive", 500, 50), ("recursive", 800, 100), ("paragraph", 0, 0), ("document", 0, 0)]
TOP_KS = (3, 5, 8)
MODES = ("vector", "hybrid")


def mean(values):
    return sum(values) / len(values) if values else 0.0


def question_number(q):
    return int(q["question_id"].lstrip("Qq"))


def pick_split(questions, split):
    if split == "dev":
        return [q for q in questions if question_number(q) <= DEV_LAST_ID]
    if split == "final":
        return [q for q in questions if question_number(q) > DEV_LAST_ID]
    return list(questions)


def retrieval_scores(retriever, questions, k, mode):
    recalls, fulls, top_answerable, top_unanswerable = [], [], [], []
    for q in questions:
        hits = retriever.search(q["question"], k, mode)
        top = max((h["score"] for h in hits), default=0.0)
        if q["unanswerable"]:
            top_unanswerable.append(top)
            continue
        found = {h["doc_id"] for h in hits}
        expected = set(q["expected_docs"])
        recalls.append(len(expected & found) / len(expected))
        fulls.append(1.0 if expected <= found else 0.0)
        top_answerable.append(top)
    return {"recall": mean(recalls), "full": mean(fulls),
            "top_answerable": top_answerable, "top_unanswerable": top_unanswerable}


def cmd_retrieval(_args):
    docs = ingest.load_documents()
    questions = ingest.load_benchmark()
    dev, final = pick_split(questions, "dev"), pick_split(questions, "final")

    rows, retrievers = [], {}
    for strategy, size, overlap in CHUNKINGS:
        for prefix in (True, False):
            chunks = ingest.make_chunks(docs, strategy, size, overlap, prefix)
            label = f"{strategy}" + (f" {size}/{overlap}" if strategy == "recursive" else "")
            label += " +title" if prefix else ""
            retriever = Retriever(chunks)
            retrievers[label] = retriever
            for mode in MODES:
                for k in TOP_KS:
                    m = retrieval_scores(retriever, dev, k, mode)
                    rows.append({"label": label, "n_chunks": len(chunks), "mode": mode, "k": k,
                                 "recall": m["recall"], "full": m["full"]})

    print("\nRETRIEVAL SWEEP on the DEV questions (Q01-Q18, answerable ones)")
    print("recall = expected documents found in the top-k chunks | full = all expected documents found\n")
    for k in TOP_KS:
        print(f"--- top-k = {k} ---")
        print(f"{'chunking':<26}{'chunks':>7}  {'mode':<7}{'recall':>8}{'full':>8}")
        for r in sorted((r for r in rows if r["k"] == k), key=lambda r: (-r["recall"], -r["full"])):
            print(f"{r['label']:<26}{r['n_chunks']:>7}  {r['mode']:<7}{r['recall']:>8.2f}{r['full']:>8.2f}")
        print()

    at_default = [r for r in rows if r["k"] == config.TOP_K]
    best = max(at_default, key=lambda r: (r["recall"], r["full"]))
    print(f"Best on DEV at top-k={config.TOP_K}: {best['label']}, mode={best['mode']} "
          f"(recall {best['recall']:.2f}, full {best['full']:.2f})")
    best_final = retrieval_scores(retrievers[best["label"]], final, config.TOP_K, best["mode"])
    print(f"  same setting on FINAL questions: recall {best_final['recall']:.2f}, full {best_final['full']:.2f}")

    default_label = (f"{config.CHUNK_STRATEGY}" +
                     (f" {config.CHUNK_SIZE}/{config.CHUNK_OVERLAP}" if config.CHUNK_STRATEGY == "recursive" else "") +
                     (" +title" if config.TITLE_PREFIX else ""))
    default_retriever = retrievers.get(default_label) or Retriever(ingest.make_chunks(docs))
    default_final = retrieval_scores(default_retriever, final, config.TOP_K, config.SEARCH_MODE)
    print(f"Your current config.py ({default_label}, mode={config.SEARCH_MODE}, top-k={config.TOP_K}) "
          f"on FINAL questions: recall {default_final['recall']:.2f}, full {default_final['full']:.2f}")

    # Similarity of the best chunk: answerable vs unanswerable (helps set ABSTAIN_BELOW)
    s = retrieval_scores(default_retriever, questions, config.TOP_K, config.SEARCH_MODE)
    print("\nBEST-CHUNK SIMILARITY with your current config.py (all 33 questions)")
    print(f"  answerable questions:   min {min(s['top_answerable']):.2f}  average {mean(s['top_answerable']):.2f}")
    print(f"  unanswerable questions: max {max(s['top_unanswerable']):.2f}  average {mean(s['top_unanswerable']):.2f}")
    print("  The unanswerable questions are about topics the corpus covers, so their similarity")
    print("  can still be high. That is why abstention mainly relies on the prompt, not on a threshold.")
    print("\nTo use a better setting, edit CHUNK_STRATEGY / CHUNK_SIZE / TITLE_PREFIX / SEARCH_MODE / TOP_K in config.py.")


def cmd_answers(args):
    docs = ingest.load_documents()
    retriever = Retriever(ingest.make_chunks(docs))
    questions = pick_split(ingest.load_benchmark(), args.split)
    if args.limit:
        questions = questions[:args.limit]

    results_dir = config.BASE_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / f"answers_{args.split}.csv"

    rows = []
    for i, q in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] {q['question_id']} ({q['type']}): {q['question'][:70]}")
        row = {"question_id": q["question_id"], "type": q["type"], "question": q["question"],
               "expected_docs": ";".join(q["expected_docs"]) or "NONE", "unanswerable": q["unanswerable"],
               "reference_answer": q["reference_answer"], "error": ""}
        try:
            res = generator.answer_question(q["question"], retriever)
            retrieved = [h["doc_id"] for h in res["hits"]]
            cited_docs = sorted({res["hits"][n - 1]["doc_id"] for n in res["cited"]})
            row.update(answer=res["answer"], abstained=res["abstained"], clarification=res["clarification"],
                       retrieved_docs=";".join(dict.fromkeys(retrieved)), cited_docs=";".join(cited_docs),
                       invalid_citations=len(res["invalid_citations"]), warning=res["warning"] or "")
        except Exception as e:       # keep going if one question fails
            print("   ERROR:", e)
            row.update(answer="", abstained=False, clarification=False, retrieved_docs="", cited_docs="",
                       invalid_citations=0, warning="", error=str(e))
        rows.append(row)
        if i < len(questions):
            time.sleep(args.delay)

    fields = ["question_id", "type", "question", "expected_docs", "retrieved_docs", "answer", "abstained",
              "clarification", "cited_docs", "invalid_citations", "warning", "error", "reference_answer", "unanswerable"]
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    done = [r for r in rows if not r["error"]]
    answerable = [r for r in done if not r["unanswerable"]]
    unanswerable = [r for r in done if r["unanswerable"]]
    print(f"\nSUMMARY ({args.split} split, {len(done)} of {len(rows)} questions completed)")
    if answerable:
        recall = mean([len(set(r["expected_docs"].split(";")) & set(r["retrieved_docs"].split(";")))
                       / len(r["expected_docs"].split(";")) for r in answerable])
        answered = [r for r in answerable if not r["abstained"]]
        cited_ok = [r for r in answered if r["cited_docs"] and
                    set(r["cited_docs"].split(";")) & set(r["expected_docs"].split(";"))]
        print(f"  Answerable questions ({len(answerable)}):")
        print(f"    retrieval recall:                          {recall:.2f}")
        print(f"    answered (did not abstain):                {len(answered)}/{len(answerable)}")
        print(f"    cites at least one expected document:      {len(cited_ok)}/{len(answered)}")
        print(f"    answers with removed/invalid citations:    {sum(1 for r in answerable if r['invalid_citations'])}")
    if unanswerable:
        abstained = sum(1 for r in unanswerable if r["abstained"])
        print(f"  Unanswerable questions: abstained correctly on {abstained}/{len(unanswerable)}")
    print(f"\nSaved to {out_path}")
    print("Open the CSV and compare 'answer' with 'reference_answer' for the manual check of")
    print("relevance, citation support, factual accuracy and abstention.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("retrieval", help="chunking / top-k / mode sweep (local, free)")
    a = sub.add_parser("answers", help="full pipeline on the benchmark (uses Gemini)")
    a.add_argument("--split", choices=["dev", "final", "all"], default="final")
    a.add_argument("--limit", type=int, help="only run the first N questions")
    a.add_argument("--delay", type=float, default=config.EVAL_DELAY, help="seconds between questions")
    args = parser.parse_args()
    cmd_retrieval(args) if args.command == "retrieval" else cmd_answers(args)


if __name__ == "__main__":
    main()