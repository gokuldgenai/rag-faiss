"""
evaluate.py - measures how well the RAG system works, with numbers.

    uv run python evaluate.py                    # full evaluation (~27 LLM answers + judging, a few cents)
    uv run python evaluate.py --retrieval-only   # search quality only: no LLM, almost free
    uv run python evaluate.py --no-judge         # skip the LLM judge (cheaper, less detail)

It answers two separate questions:
  1. RETRIEVAL: did search put the right passages in the top 5?
     Compared for dense only (FAISS), BM25 only, and hybrid - so you can see what hybrid buys.
  2. ANSWERS: given those passages, did the LLM answer correctly, stick to the
     sources, cite properly, and refuse when the documents don't have the answer?

Every run is saved to eval_results/ so you can compare runs after changing a setting.
"""

import argparse
import json
import logging
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from pipeline import configure_logging, get_pipeline
from settings import PROJECT_DIR, get_settings

EVAL_FILE = PROJECT_DIR / "data" / "eval_set.json"
RESULTS_DIR = PROJECT_DIR / "eval_results"


# ================================================================ 1. retrieval metrics

def matches(chunk, expected):
    """Does a retrieved chunk match one expected source? Same file, and the section contains the text."""
    return chunk.source == expected["source"] and expected["section"].lower() in chunk.section.lower()


def retrieval_scores(hits, expected_sources):
    """
    hit      - 1 if ANY expected source is in the results, else 0
    recall   - share of the expected sources that were found (matters for multi-document questions)
    rr       - 1 / rank of the first relevant passage (1.0 = it came first), 0 if none
    """
    found = [any(matches(h.chunk, e) for h in hits) for e in expected_sources]
    first_rank = next((rank for rank, h in enumerate(hits, start=1)
                       if any(matches(h.chunk, e) for e in expected_sources)), None)
    return {
        "hit": 1.0 if any(found) else 0.0,
        "recall": sum(found) / len(found),
        "rr": 1.0 / first_rank if first_rank else 0.0,
    }


def evaluate_retrieval(pipeline, questions, k):
    """Score dense-only, BM25-only and hybrid search on every answerable question."""
    modes = {
        "dense (FAISS)": lambda q: pipeline.retriever.dense_search(q, k),
        "bm25": lambda q: pipeline.retriever.bm25_search(q, k),
        "hybrid (RRF)": lambda q: pipeline.retriever.retrieve(q, top_n=k),
    }
    results = {}
    for name, search in modes.items():
        rows = []
        for q in questions:
            if q["type"] == "unanswerable":
                continue
            scores = retrieval_scores(search(q["question"]), q["expected_sources"])
            rows.append({"id": q["id"], "type": q["type"], **scores})
        results[name] = rows
    return results


# ================================================================ 2. answer metrics

JUDGE_PROMPT = """You are grading an AI assistant's answer to an employee's question.

You get: the question, a reference answer written by a human, the source passages the assistant
was given, and the assistant's answer. Grade two things:

- "correct": true if the answer gives the same key facts as the reference answer (wording can
  differ; extra true details are fine; missing or wrong key facts make it false).
- "faithful": true if EVERY factual claim in the answer is supported by the source passages
  (a claim not found in the passages makes it false, even if it happens to be true).

Reply with JSON only: {"correct": true/false, "faithful": true/false, "reason": "<one short sentence>"}"""


def judge(client, model, question, reference, sources_text, answer_text):
    """Ask an LLM to grade one answer. Returns a dict with correct, faithful, reason."""
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},        # forces valid JSON back
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": (
                f"QUESTION:\n{question}\n\nREFERENCE ANSWER:\n{reference}\n\n"
                f"SOURCE PASSAGES:\n{sources_text}\n\nASSISTANT'S ANSWER:\n{answer_text}")},
        ],
    )
    try:
        verdict = json.loads(response.choices[0].message.content)
    except (json.JSONDecodeError, TypeError):
        verdict = {"correct": False, "faithful": False, "reason": "judge returned invalid JSON"}
    usage = response.usage
    verdict["judge_cost"] = (usage.prompt_tokens * 0.40 + usage.completion_tokens * 1.60) / 1_000_000
    return verdict


def keyword_check(answer_text, must_include):
    """
    Cheap check without an LLM: does the answer contain every required fact?
    Each item can list alternatives separated by "|", e.g. "1 hour|one hour".
    """
    text = answer_text.lower()
    return all(any(option.lower() in text for option in item.split("|")) for item in must_include)


def evaluate_answers(pipeline, questions, use_judge):
    rows = []
    for i, q in enumerate(questions, start=1):
        print(f"  [{i:>2}/{len(questions)}] {q['question'][:70]}", flush=True)
        answer = pipeline.ask(q["question"])
        answerable = q["type"] != "unanswerable"
        row = {
            "id": q["id"], "type": q["type"], "question": q["question"], "answer": answer.text,
            "refused": answer.is_refusal,
            "refusal_correct": answer.is_refusal != answerable,   # refuse exactly when unanswerable
            "has_citation": bool(answer.citations),
            "invalid_citations": answer.invalid_citations,
            "keywords_ok": keyword_check(answer.text, q["must_include"]) if answerable else None,
            "cost": answer.cost_usd,
            "latency_ms": answer.retrieval_ms + answer.latency_ms,
        }
        if use_judge and answerable and not answer.is_refusal:
            sources_text = pipeline.generator.format_sources(answer.sources)
            verdict = judge(pipeline.generator.client, pipeline.settings.llm_model,
                            q["question"], q["reference"], sources_text, answer.text)
            row.update(correct=bool(verdict.get("correct")), faithful=bool(verdict.get("faithful")),
                       judge_reason=verdict.get("reason", ""), judge_cost=verdict["judge_cost"])
        elif answerable:
            row.update(correct=False if answer.is_refusal else None,
                       faithful=None, judge_reason="refused" if answer.is_refusal else "", judge_cost=0.0)
        rows.append(row)
    return rows


# ================================================================ 3. summarising

def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def percentile(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(p / 100 * (len(ordered) - 1))))] if ordered else 0


def pct(value):
    return "  -  " if value is None else f"{value * 100:4.0f}%"


def print_retrieval(results, k):
    print(f"\nRETRIEVAL  (answerable questions, top {k})")
    print(f"  {'mode':<15} {'Hit@' + str(k):>7} {'Recall@' + str(k):>9} {'MRR':>6}")
    for mode, rows in results.items():
        print(f"  {mode:<15} {pct(mean(r['hit'] for r in rows)):>7} "
              f"{pct(mean(r['recall'] for r in rows)):>9} {mean(r['rr'] for r in rows):>6.2f}")

    print("\n  MRR by question type:")
    types = sorted({r["type"] for rows in results.values() for r in rows})
    print("  " + f"{'':<15}" + "".join(f"{t:>12}" for t in types))
    for mode, rows in results.items():
        by_type = defaultdict(list)
        for r in rows:
            by_type[r["type"]].append(r["rr"])
        print("  " + f"{mode:<15}" + "".join(f"{mean(by_type[t]):>12.2f}" for t in types))


def print_answers(rows):
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    total_cost = sum(r["cost"] + r.get("judge_cost", 0.0) for r in rows)
    latencies = [r["latency_ms"] for r in rows]

    print(f"\nANSWERS  ({len(answerable)} answerable, {len(unanswerable)} unanswerable)")
    print(f"  Correct (LLM judge)             {pct(mean(r.get('correct') for r in answerable))}")
    print(f"  Faithful to sources (judge)     {pct(mean(r.get('faithful') for r in answerable))}")
    print(f"  Contains key facts (keywords)   {pct(mean(r['keywords_ok'] for r in answerable))}")
    print(f"  Answers with a citation         {pct(mean(r['has_citation'] for r in answerable))}")
    print(f"  Wrongly refused (answerable)    {pct(mean(r['refused'] for r in answerable))}   <- lower is better")
    print(f"  Correctly refused (unanswerable){pct(mean(r['refused'] for r in unanswerable))}")
    print(f"  Answers with made-up citations  {pct(mean(bool(r['invalid_citations']) for r in rows))}   <- lower is better")
    print(f"\n  Latency: median {percentile(latencies, 50):.0f} ms, p95 {percentile(latencies, 95):.0f} ms")
    print(f"  Cost of this run: ${total_cost:.4f} (answers + judging)")

    problems = [r for r in rows if not r["refusal_correct"] or r.get("correct") is False
                or r.get("faithful") is False or r["invalid_citations"]]
    if problems:
        print("\n  Questions to look at:")
        for r in problems:
            flags = []
            if not r["refusal_correct"]:
                flags.append("should have refused" if r["type"] == "unanswerable" else "wrongly refused")
            if r.get("correct") is False and r["refusal_correct"]:
                flags.append("incorrect")
            if r.get("faithful") is False:
                flags.append("unfaithful")
            if r["invalid_citations"]:
                flags.append(f"made-up citation {r['invalid_citations']}")
            print(f"   {r['id']} [{', '.join(flags)}] {r['question']}")
            print(f"        answer: {r['answer'][:150]}")
            if r.get("judge_reason") and r["judge_reason"] != "refused":
                print(f"        judge:  {r['judge_reason']}")


# ================================================================ 4. main

def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG system.")
    parser.add_argument("--retrieval-only", action="store_true", help="skip answer generation (no LLM cost)")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    parser.add_argument("--limit", type=int, help="only use the first N questions")
    args = parser.parse_args()

    configure_logging("ERROR")
    settings = get_settings()
    questions = json.loads(EVAL_FILE.read_text())[: args.limit]
    pipeline = get_pipeline()
    k = settings.final_top_k
    started = time.perf_counter()

    print(f"Evaluating {len(questions)} questions · index {settings.faiss_index_type} · "
          f"chunks {settings.chunk_size_tokens} tokens · top {k} · LLM {settings.llm_model}")

    retrieval = evaluate_retrieval(pipeline, questions, k)
    answers = []
    if not args.retrieval_only:
        print("\nAnswering questions:")
        answers = evaluate_answers(pipeline, questions, use_judge=not args.no_judge)

    print_retrieval(retrieval, k)
    if answers:
        print_answers(answers)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({
        "settings": {"index_type": settings.faiss_index_type, "chunk_size": settings.chunk_size_tokens,
                     "chunk_overlap": settings.chunk_overlap_tokens, "top_k": k,
                     "llm_model": settings.llm_model, "embedding_model": settings.embedding_model},
        "retrieval": retrieval, "answers": answers,
    }, indent=2))
    print(f"\nSaved to {out.relative_to(PROJECT_DIR)}  ({time.perf_counter() - started:.0f}s)")


if __name__ == "__main__":
    main()