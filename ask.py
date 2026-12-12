"""
ask.py - ask the documents a question from the terminal.

    uv run python ask.py "How many sick days do I get?"
    uv run python ask.py "What does NC-4031 mean?" --show-sources
    uv run python ask.py                       # no question: keep asking in a loop

--show-sources prints ALL the passages the model was given (not just the ones
it cited), with where each came from in the search - useful for debugging.
"""

import argparse
import sys

from pipeline import configure_logging, get_pipeline


def show_sources(hits):
    print("\n  Passages given to the model:")
    for number, hit in enumerate(hits, start=1):
        c = hit.chunk
        found_by = ", ".join(f"{name} #{rank}" for name, rank
                             in (("dense", hit.dense_rank), ("bm25", hit.bm25_rank)) if rank)
        print(f"   [{number}] {c.source} p.{c.page} - {(c.section or c.title)[:55]}"
              f"{'  (ARCHIVED)' if c.status == 'archived' else ''}   <- {found_by}")


def answer_question(pipeline, question, with_sources):
    hits = pipeline.retrieve(question)
    if with_sources:
        show_sources(hits)

    print("\nA: ", end="", flush=True)
    answer = None
    for event in pipeline.stream(question, hits):
        if event["type"] == "token":
            print(event["text"], end="", flush=True)
        else:
            answer = event["answer"]
    print("\n")

    for s in answer.citations:
        c = s.chunk
        print(f"   [{s.number}] {c.source}, p.{c.page} - {c.section or c.title}"
              + ("  (ARCHIVED)" if c.status == "archived" else ""))
    if answer.invalid_citations:
        print(f"   ⚠ cited sources that don't exist: {answer.invalid_citations}")
    print(f"   {answer.input_tokens} in / {answer.output_tokens} out tokens · ${answer.cost_usd:.5f} · "
          f"search {answer.retrieval_ms:.0f} ms + answer {answer.latency_ms:.0f} ms"
          + (" · REFUSED" if answer.is_refusal else ""))


def main():
    parser = argparse.ArgumentParser(description="Ask the NimbusCloud documents a question.")
    parser.add_argument("question", nargs="?", help="your question, in quotes (leave out for a loop)")
    parser.add_argument("--show-sources", action="store_true", help="print every passage given to the model")
    args = parser.parse_args()

    configure_logging("ERROR")          # keep the terminal clean (problems are printed under each answer)
    try:
        pipeline = get_pipeline()
    except FileNotFoundError:
        print("No index found. Run `uv run python ingest.py` first.")
        sys.exit(1)

    if args.question:
        answer_question(pipeline, args.question, args.show_sources)
        return

    print("Ask a question (press Enter on an empty line to quit).")
    while True:
        question = input("\nQ: ").strip()
        if not question:
            break
        answer_question(pipeline, question, args.show_sources)


if __name__ == "__main__":
    main()