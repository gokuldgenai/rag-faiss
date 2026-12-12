"""
embedder.py - turns text into vectors, with a disk cache so the same text is never paid for twice.

    from embedder import get_embedder
    embedder = get_embedder()
    vectors = embedder.embed_documents(["text one", "text two"])   # NumPy array, shape (2, 1536)
    query_vector = embedder.embed_query("how many sick days?")    # NumPy array, shape (1536,)

How the cache works:
    Every text gets a fingerprint (SHA-256 of model name + text). Before calling
    the model, we look the fingerprint up in a small SQLite database on disk.
    Found -> reuse the saved vector (free, instant). Not found -> embed it, then save it.
    Change one chunk out of 10,000 and only that one chunk is re-embedded.

Run `uv run python embedder.py` twice: the second run costs $0 and makes 0 API calls.
"""

import hashlib
import logging
import sqlite3
import threading
import time
from functools import lru_cache

import numpy as np

from settings import get_settings

logger = logging.getLogger(__name__)

# USD per 1 million tokens (OpenAI pricing page, checked Nov 2026). Used only for the cost estimate.
PRICE_PER_MILLION_TOKENS = {"text-embedding-3-small": 0.02, "text-embedding-3-large": 0.13}
BATCH_SIZE = 100          # texts per API request


# ================================================================ 1. the cache

class EmbeddingCache:
    """
    A tiny key-value store in SQLite (a database that is just one file, built into Python).
    key   = fingerprint of (model name + text)
    value = the vector, stored as raw bytes
    """

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False + a lock: safe to use from FastAPI's worker threads later
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.db.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB)")
            self.db.commit()

    @staticmethod
    def make_key(model, text):
        """Same model + same text -> same key. Change either, and the key changes."""
        return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()

    def get_many(self, keys):
        """Return {key: vector} for the keys that are already cached."""
        found = {}
        with self.lock:
            for key in keys:
                row = self.db.execute("SELECT vector FROM embeddings WHERE key = ?", (key,)).fetchone()
                if row:
                    found[key] = np.frombuffer(row[0], dtype=np.float32)
        return found

    def put_many(self, items):
        """Save {key: vector} pairs."""
        with self.lock:
            self.db.executemany(
                "INSERT OR REPLACE INTO embeddings (key, vector) VALUES (?, ?)",
                [(key, vector.astype(np.float32).tobytes()) for key, vector in items.items()],
            )
            self.db.commit()


# ================================================================ 2. the embedder everyone uses

class Embedder:
    def __init__(self, settings=None):
        from openai import OpenAI

        settings = settings or get_settings()
        self.model_name = settings.embedding_model
        # The OpenAI client already retries rate limits and network errors with
        # exponential backoff. We just raise the number of attempts from 2 to 5,
        # and stop any single request from hanging longer than 60 seconds.
        self.client = OpenAI(api_key=settings.openai_api_key.get_secret_value(),
                             max_retries=5, timeout=60)
        self.cache = EmbeddingCache(settings.storage_dir / "embedding_cache.sqlite")
        self.stats = {"cache_hits": 0, "embedded": 0, "tokens": 0}

    def _call_openai(self, texts):
        """Send texts to OpenAI in batches. Returns (vectors, tokens_billed)."""
        vectors, tokens = [], 0
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            response = self.client.embeddings.create(model=self.model_name, input=batch)
            # Each result carries .index = which input it belongs to; sort to keep the order safe
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
            tokens += response.usage.total_tokens
        return np.array(vectors, dtype=np.float32), tokens

    def embed_documents(self, texts):
        """
        Embed a list of texts. Returns a NumPy float32 array with one row per text,
        each row normalized to length 1 (so inner product = cosine similarity).
        """
        if not texts:
            raise ValueError("embed_documents() needs at least one text")

        keys = [EmbeddingCache.make_key(self.model_name, t) for t in texts]
        cached = self.cache.get_many(set(keys))

        # Texts not in the cache. A dict can't hold the same key twice,
        # so if the same text appears twice we still embed (and pay for) it once.
        missing = {key: text for key, text in zip(keys, texts) if key not in cached}

        if missing:
            started = time.perf_counter()
            new_vectors, tokens = self._call_openai(list(missing.values()))
            new = dict(zip(missing.keys(), new_vectors))
            self.cache.put_many(new)
            cached.update(new)
            self.stats["embedded"] += len(new)
            self.stats["tokens"] += tokens
            logger.info("Embedded %d new texts with %s (%d tokens, %.1fs)",
                        len(new), self.model_name, tokens, time.perf_counter() - started)

        self.stats["cache_hits"] += len(texts) - len(missing)
        vectors = np.stack([cached[key] for key in keys])       # back in the original order
        return normalize(vectors)

    def embed_query(self, text):
        """Embed one search question. Returns a single vector (1-D array)."""
        return self.embed_documents([text])[0]

    @property
    def cost_usd(self):
        """Estimated cost of the API calls made by this Embedder so far."""
        price = PRICE_PER_MILLION_TOKENS.get(self.model_name, 0.0)
        return self.stats["tokens"] / 1_000_000 * price


def normalize(vectors):
    """
    Scale every row to length 1. Rows that are all zeros are left as they are.

    OpenAI already returns length-1 vectors, so this is a cheap safety net:
    the FAISS index in Step 6 compares vectors by inner product, and inner
    product only equals cosine similarity when every vector has length 1.
    """
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(lengths == 0, 1, lengths)


@lru_cache
def get_embedder():
    """One shared Embedder for the whole app (the model and the cache load only once)."""
    return Embedder()


# ================================================================ demo

if __name__ == "__main__":
    from chunker import chunk_pages
    from loaders import load_documents

    settings = get_settings()
    logging.basicConfig(level="INFO", format="%(levelname)-7s %(message)s")

    chunks = chunk_pages(load_documents(settings.docs_dir),
                         settings.chunk_size_tokens, settings.chunk_overlap_tokens)
    embedder = get_embedder()

    vectors = embedder.embed_documents([c.text_for_embedding for c in chunks])
    print(f"\n{len(chunks)} chunks -> vectors of shape {vectors.shape} with {embedder.model_name}")
    print(f"Cache hits: {embedder.stats['cache_hits']}   newly embedded: {embedder.stats['embedded']}   "
          f"tokens: {embedder.stats['tokens']}   cost: ${embedder.cost_usd:.6f}")

    # A first taste of retrieval: compare one question with every chunk (brute force).
    question = "How many sick days do I get?"
    scores = vectors @ embedder.embed_query(question)      # cosine similarity with every chunk
    print(f'\nTop 3 chunks for "{question}":')
    for i in np.argsort(-scores)[:3]:
        c = chunks[i]
        print(f"  {scores[i]:.3f}  {c.source} p.{c.page} [{c.status}]  {c.section or '(intro)'}")