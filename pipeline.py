"""
pipeline.py - connects every piece into one RAG system.

    INGEST (offline):  documents -> pages -> chunks -> vectors -> FAISS index on disk
    ASK (online):      question -> hybrid search (FAISS + BM25) -> top passages -> LLM -> cited answer

Used by the command-line tools (ingest.py, ask.py), the API (Step 11) and evaluation (Step 13):

    from pipeline import run_ingest, get_pipeline

    summary = run_ingest()                       # build the index
    pipeline = get_pipeline()                    # load it once
    answer = pipeline.ask("How many sick days do I get?")
"""

import logging
import time
from functools import lru_cache

from bm25_store import BM25Store
from chunker import chunk_pages
from embedder import get_embedder
from generator import get_generator
from hybrid import HybridRetriever
from loaders import load_documents
from settings import get_settings
from vector_store import FaissStore

logger = logging.getLogger("rag")


def configure_logging(level=None):
    """One logging format for the whole app. Call once at startup."""
    logging.basicConfig(
        level=level or get_settings().log_level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "openai", "faiss"):            # libraries that log every HTTP call
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ================================================================ INGEST

def run_ingest(settings=None):
    """
    Build the whole index from the documents folder and save it to storage/.
    Safe to run again at any time: unchanged chunks come from the embedding
    cache (free), and the new index replaces the old one only once fully written.
    Returns a summary dict.
    """
    settings = settings or get_settings()
    started = time.perf_counter()

    pages = load_documents(settings.docs_dir)
    if not pages:
        raise ValueError(f"No readable documents found in {settings.docs_dir}")

    chunks = chunk_pages(pages, settings.chunk_size_tokens, settings.chunk_overlap_tokens)

    embedder = get_embedder()
    tokens_before = embedder.stats["tokens"]
    embedded_before = embedder.stats["embedded"]
    vectors = embedder.embed_documents([c.text_for_embedding for c in chunks])

    store = FaissStore.build(chunks, vectors, settings.faiss_index_type,
                             settings.hnsw_m, settings.hnsw_ef_search)
    store.save(settings.storage_dir, settings.embedding_model)

    tokens = embedder.stats["tokens"] - tokens_before
    summary = {
        "files": len({p.source for p in pages}),
        "pages": len(pages),
        "chunks": len(chunks),
        "newly_embedded": embedder.stats["embedded"] - embedded_before,
        "from_cache": len(chunks) - (embedder.stats["embedded"] - embedded_before),
        "embedding_tokens": tokens,
        "embedding_cost_usd": round(tokens / 1_000_000 * 0.02, 6),
        "index_type": settings.faiss_index_type,
        "seconds": round(time.perf_counter() - started, 2),
    }
    logger.info("Ingest finished: %s", summary)
    return summary


# ================================================================ ASK

class RAGPipeline:
    """Holds everything needed to answer questions, loaded once and reused."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.embedder = get_embedder()
        self.generator = get_generator()
        self.reload()

    def reload(self):
        """(Re)load the saved index from disk - call after run_ingest() to pick up new documents."""
        self.store = FaissStore.load(self.settings.storage_dir, self.settings.embedding_model)
        self.bm25 = BM25Store(self.store.chunks)          # rebuilt from the same chunks: always in sync
        self.retriever = HybridRetriever(self.store, self.bm25, self.embedder, self.settings)
        logger.info("Pipeline ready: %d chunks", len(self.store))

    def retrieve(self, question):
        """Hybrid search: the best passages for this question, best first."""
        return self.retriever.retrieve(question, top_n=self.settings.final_top_k)

    def stream(self, question, hits=None):
        """
        Answer word by word. Yields {"type": "token", "text": ...} events, then
        {"type": "done", "answer": Answer}. Pass `hits` if you already retrieved them.
        """
        started = time.perf_counter()
        if hits is None:
            hits = self.retrieve(question)
        retrieval_ms = (time.perf_counter() - started) * 1000

        for event in self.generator.stream(question, hits):
            if event["type"] == "done":
                answer = event["answer"]
                answer.retrieval_ms = retrieval_ms
                self._log(answer)
            yield event

    def ask(self, question):
        """Same as stream(), but returns only the finished Answer."""
        for event in self.stream(question):
            if event["type"] == "done":
                return event["answer"]

    @staticmethod
    def _log(answer):
        """One log line per question: what production monitoring is built on."""
        logger.info(
            "answered | sources=%d cited=%d invalid_citations=%d refusal=%s | "
            "tokens in=%d out=%d cost=$%.5f | retrieval=%.0fms generation=%.0fms",
            len(answer.sources), len(answer.citations), len(answer.invalid_citations),
            answer.is_refusal, answer.input_tokens, answer.output_tokens, answer.cost_usd,
            answer.retrieval_ms, answer.latency_ms,
        )


@lru_cache
def get_pipeline():
    """One shared pipeline for the whole app (index, embedder and LLM client load once)."""
    return RAGPipeline()