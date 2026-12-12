"""
hybrid.py - runs BOTH searches (FAISS by meaning, BM25 by keywords) and merges
their results with Reciprocal Rank Fusion (RRF).

    retriever = HybridRetriever(vector_store, bm25_store, embedder)
    results = retriever.retrieve("What does NC-4031 mean?", top_n=20)
    # -> [FusedHit(chunk, score, dense_rank, bm25_rank), ...] best first

RRF in one line: a chunk scores 1/(60 + rank) in EACH list it appears in,
and the scores are added up. Chunks that BOTH searches rank highly win.

Run `uv run python hybrid.py` to compare dense-only, BM25-only and hybrid.
"""

from dataclasses import dataclass

from settings import get_settings


@dataclass
class FusedHit:
    chunk: object            # a Chunk
    score: float             # the RRF score (only useful for comparing within one search)
    dense_rank: int | None   # position in the FAISS results (1 = best), None if not found there
    bm25_rank: int | None    # position in the BM25 results, None if not found there


def reciprocal_rank_fusion(ranked_lists, k=60):
    """
    Merge several ranked lists of Hits into one.

    ranked_lists: {"dense": [Hit, Hit, ...], "bm25": [Hit, ...]}  - each best first
    Returns FusedHits sorted by RRF score, best first.

    Only RANKS are used, never the raw scores: cosine similarity (0 to 1) and
    BM25 (0 to 20+) are on different scales, so adding them directly would be meaningless.
    """
    scores, chunks, ranks = {}, {}, {}

    for name, hits in ranked_lists.items():
        for rank, hit in enumerate(hits, start=1):
            chunk_id = hit.chunk.chunk_id
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            chunks[chunk_id] = hit.chunk
            ranks.setdefault(chunk_id, {})[name] = rank

    ordered = sorted(scores, key=scores.get, reverse=True)
    return [
        FusedHit(chunk=chunks[cid], score=scores[cid],
                 dense_rank=ranks[cid].get("dense"), bm25_rank=ranks[cid].get("bm25"))
        for cid in ordered
    ]


class HybridRetriever:

    def __init__(self, vector_store, bm25_store, embedder, settings=None):
        settings = settings or get_settings()
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.embedder = embedder
        self.candidates = settings.candidates_per_retriever      # 20 from each search
        self.rrf_k = settings.rrf_k                              # 60

    def dense_search(self, query, k):
        return self.vector_store.search(self.embedder.embed_query(query), k)

    def bm25_search(self, query, k):
        return self.bm25_store.search(query, k)

    def retrieve(self, query, top_n=None):
        """Top candidates from both searches, fused with RRF. Best first."""
        dense = self.dense_search(query, self.candidates)
        keyword = self.bm25_search(query, self.candidates)
        fused = reciprocal_rank_fusion({"dense": dense, "bm25": keyword}, k=self.rrf_k)
        return fused[:top_n] if top_n else fused


# ================================================================ demo

if __name__ == "__main__":
    import logging

    from bm25_store import BM25Store
    from embedder import get_embedder
    from vector_store import FaissStore

    logging.basicConfig(level="WARNING")
    settings = get_settings()

    # Uses the index saved by vector_store.py, so run that first
    store = FaissStore.load(settings.storage_dir, settings.embedding_model)
    retriever = HybridRetriever(store, BM25Store(store.chunks), get_embedder())

    def label(chunk):
        return f"{chunk.source.split('.')[0][:22]} > {(chunk.section or '(intro)')[-38:]}"

    questions = [
        "What does error NC-4031 mean?",                         # exact code: BM25 should help
        "my access token stopped working after an hour",         # no code: meaning should help
        "Can I use text messages for two-factor login?",         # "SMS" in the doc: meaning
        "What is the Pro plan rate limit?",                      # both
    ]
    for q in questions:
        print(f'\n"{q}"')
        dense = retriever.dense_search(q, 3)
        keyword = retriever.bm25_search(q, 3)
        fused = retriever.retrieve(q, 3)
        for i in range(3):
            d = label(dense[i].chunk) if i < len(dense) else "-"
            b = label(keyword[i].chunk) if i < len(keyword) else "-"
            f = fused[i]
            print(f"  {i + 1}. dense : {d}")
            print(f"     bm25  : {b}")
            print(f"     HYBRID: {label(f.chunk)}   (dense #{f.dense_rank}, bm25 #{f.bm25_rank})")