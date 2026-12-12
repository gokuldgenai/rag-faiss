"""
ingest.py - build (or rebuild) the search index from the documents in data/docs/.

    uv run python ingest.py

Run it once at the start, and again whenever documents are added, changed or removed.
Unchanged text is never re-embedded (it comes from the cache), so re-running is cheap.
"""

import sys

from pipeline import configure_logging, run_ingest
from settings import get_settings


def main():
    configure_logging()
    settings = get_settings()
    print(f"Ingesting documents from {settings.docs_dir} ...\n")

    try:
        s = run_ingest(settings)
    except Exception as error:
        print(f"\nIngest failed: {error}")
        sys.exit(1)                 # a non-zero exit code tells scripts and CI that it failed

    print("\nDone.")
    print(f"  {s['files']} files -> {s['pages']} pages -> {s['chunks']} chunks")
    print(f"  embeddings: {s['newly_embedded']} new, {s['from_cache']} from cache "
          f"({s['embedding_tokens']} tokens, ${s['embedding_cost_usd']:.6f})")
    print(f"  index: {s['index_type']} saved to {settings.storage_dir}  ({s['seconds']}s)")


if __name__ == "__main__":
    main()