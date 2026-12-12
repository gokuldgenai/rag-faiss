"""
benchmark_faiss.py - Flat vs HNSW: how much faster is HNSW, and how much accuracy does it cost?

Our 59 real chunks are far too few to measure speed, so this makes SYNTHETIC vectors
of the same size as OpenAI's (1536 numbers). No API calls, no cost.

The vectors are generated in clusters ("topics"), because real embeddings cluster:
chunks about leave sit near each other, chunks about API errors sit near each other.
Purely random vectors have no structure at all and make HNSW look far worse than it is.

    uv run python benchmark_faiss.py                 # 20,000 vectors
    uv run python benchmark_faiss.py --n 50000       # bigger (needs more memory and time)

What it measures:
    build time   - how long it takes to add all vectors to the index
    ms / query   - average time for one search
    recall@10    - of the TRUE top 10 (found by Flat, which is exact),
                   how many did HNSW also find? 1.00 = perfect
"""

import argparse
import os
import time

import faiss
import numpy as np


def clustered_unit_vectors(n, dim, topics, seed, noise=0.8):
    """
    n vectors spread over `topics` clusters. Each vector = its topic's centre + random noise.
    Bigger noise = looser clusters. All vectors are normalized to length 1, like real embeddings.
    """
    rng = np.random.default_rng(seed)
    centres = np.random.default_rng(0).standard_normal((topics, dim)).astype(np.float32)
    faiss.normalize_L2(centres)
    topic_of_each = rng.integers(0, topics, size=n)
    vectors = centres[topic_of_each] + noise * rng.standard_normal((n, dim)).astype(np.float32) / np.sqrt(dim)
    vectors = vectors.astype(np.float32)
    faiss.normalize_L2(vectors)
    return vectors


def timed_search(index, queries, k):
    """Search every query one at a time (like real users) and return results + ms per query."""
    all_ids = []
    start = time.perf_counter()
    for q in queries:
        _, ids = index.search(q.reshape(1, -1), k)
        all_ids.append(ids[0])
    ms = (time.perf_counter() - start) / len(queries) * 1000
    return np.array(all_ids), ms


def recall_at_k(true_ids, found_ids):
    """Average share of the true top-k that were also found."""
    per_query = [len(set(t) & set(f)) / len(t) for t, f in zip(true_ids, found_ids)]
    return sum(per_query) / len(per_query)


def main():
    parser = argparse.ArgumentParser(description="Benchmark FAISS Flat vs HNSW.")
    parser.add_argument("--n", type=int, default=20_000, help="number of vectors")
    parser.add_argument("--dim", type=int, default=1536)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--topics", type=int, default=200, help="number of clusters")
    args = parser.parse_args()

    print(f"Generating {args.n:,} clustered vectors of size {args.dim} ({args.topics} topics)...")
    data = clustered_unit_vectors(args.n, args.dim, args.topics, seed=1)
    queries = clustered_unit_vectors(args.queries, args.dim, args.topics, seed=2)

    # ---------------------------------------------------------------- Flat (exact = ground truth)
    start = time.perf_counter()
    flat = faiss.IndexFlatIP(args.dim)
    flat.add(data)
    flat_build = time.perf_counter() - start
    faiss.omp_set_num_threads(1)                   # searches: one CPU core, so timings are fair
    true_ids, flat_ms = timed_search(flat, queries, args.k)

    rows = [("Flat (exact)", "-", flat_build, flat_ms, 1.0)]

    # ---------------------------------------------------------------- HNSW
    faiss.omp_set_num_threads(os.cpu_count() or 1)  # building the graph is slow: use every core
    start = time.perf_counter()
    hnsw = faiss.IndexHNSWFlat(args.dim, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 200
    hnsw.add(data)
    hnsw_build = time.perf_counter() - start
    faiss.omp_set_num_threads(1)

    for ef in (16, 64, 256):                       # the main tuning knob: search effort
        hnsw.hnsw.efSearch = ef
        found, ms = timed_search(hnsw, queries, args.k)
        rows.append((f"HNSW", ef, hnsw_build, ms, recall_at_k(true_ids, found)))

    # ---------------------------------------------------------------- report
    print(f"\n{args.n:,} vectors · {args.queries} queries · top {args.k}\n")
    print(f"{'index':<14} {'efSearch':>8} {'build (s)':>10} {'ms/query':>9} {'speed-up':>9} {'recall@10':>10}")
    for name, ef, build, ms, recall in rows:
        print(f"{name:<14} {str(ef):>8} {build:>10.1f} {ms:>9.2f} {flat_ms / ms:>8.1f}x {recall:>10.2f}")

    print("\nHNSW trades a little recall for speed; efSearch is the dial between them.")
    print("The speed-up grows with the number of vectors: Flat's cost grows with every vector added.")


if __name__ == "__main__":
    main()