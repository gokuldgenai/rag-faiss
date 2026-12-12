"""
vector_store.py - stores chunk vectors in FAISS and the chunks themselves next to them.

FAISS only stores vectors and answers with ROW POSITIONS (0, 1, 2...).
This class keeps the "coat-check notebook" - a list of chunks in the same
order - so that row 7 in FAISS always means self.chunks[7].

Files saved in storage/:
    faiss.index      the vectors (FAISS's own format)
    chunks.jsonl     one chunk per line, same order as the FAISS rows
    manifest.json    which embedding model / index type built them, and how many rows

    store = FaissStore.build(chunks, vectors, index_type="hnsw")
    store.save(settings.storage_dir)
    store = FaissStore.load(settings.storage_dir, embedding_model="text-embedding-3-small")
    hits = store.search(query_vector, k=5)        # -> [Hit(chunk, score), ...]

Run `uv run python vector_store.py` to build, save, reload and search the index.
"""

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from chunker import Chunk

logger = logging.getLogger(__name__)

INDEX_FILE, CHUNKS_FILE, MANIFEST_FILE = "faiss.index", "chunks.jsonl", "manifest.json"


@dataclass
class Hit:
    """One search result: the chunk, and how similar it is to the question (cosine, -1 to 1)."""
    chunk: Chunk
    score: float


class FaissStore:

    def __init__(self, dim, index_type="hnsw", hnsw_m=32, ef_search=64):
        self.dim = dim
        self.index_type = index_type
        self.index = self._new_index(dim, index_type, hnsw_m, ef_search)
        self.chunks = []                      # the notebook: chunks[i] belongs to FAISS row i

    # ------------------------------------------------------------ creating an empty index

    @staticmethod
    def _new_index(dim, index_type, hnsw_m, ef_search):
        """
        flat - compares the question with EVERY vector. Exact, simple, fine up to ~100k vectors.
        hnsw - a graph that jumps to the right neighbourhood. Approximate, much faster at scale.
        Both use INNER PRODUCT, which equals cosine similarity because our vectors have length 1.
        """
        if index_type == "flat":
            return faiss.IndexFlatIP(dim)
        if index_type == "hnsw":
            index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 200    # how carefully the graph is built (once, at add time)
            index.hnsw.efSearch = ef_search    # how hard each search looks (every query)
            return index
        raise ValueError(f"Unknown index type: {index_type!r} (use 'flat' or 'hnsw')")

    # ------------------------------------------------------------ adding

    def add(self, chunks, vectors):
        """Add chunks and their vectors TOGETHER, so the two lists can never drift apart."""
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)     # FAISS needs float32, in one block
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors - they must match")
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"Expected vectors of size {self.dim}, got shape {vectors.shape}")

        self.index.add(vectors)               # FAISS: rows len(self.chunks) ... onwards
        self.chunks.extend(chunks)            # notebook: same positions

    @classmethod
    def build(cls, chunks, vectors, index_type="hnsw", hnsw_m=32, ef_search=64):
        """Create a new store and fill it in one go."""
        store = cls(dim=vectors.shape[1], index_type=index_type, hnsw_m=hnsw_m, ef_search=ef_search)
        store.add(chunks, vectors)
        return store

    # ------------------------------------------------------------ searching

    def search(self, query_vector, k=5):
        """Return the k chunks whose vectors are closest to the question's vector, best first."""
        if not self.chunks:
            return []
        query = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)   # FAISS wants a 2-D batch
        k = min(k, len(self.chunks))

        scores, positions = self.index.search(query, k)

        hits = []
        for position, score in zip(positions[0], scores[0]):
            if position == -1:                # FAISS pads with -1 when it found fewer than k
                continue
            hits.append(Hit(chunk=self.chunks[position], score=float(score)))
        return hits

    def __len__(self):
        return len(self.chunks)

    # ------------------------------------------------------------ saving and loading

    def save(self, folder, embedding_model):
        """
        Save the index, the chunks and a manifest. Each file is written to a temporary
        name first and then renamed, so a crash half-way never leaves a half-written file.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(folder / (INDEX_FILE + ".tmp")))

        with open(folder / (CHUNKS_FILE + ".tmp"), "w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

        manifest = {
            "embedding_model": embedding_model,
            "index_type": self.index_type,
            "dim": self.dim,
            "count": len(self.chunks),
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (folder / (MANIFEST_FILE + ".tmp")).write_text(json.dumps(manifest, indent=2))

        for name in (INDEX_FILE, CHUNKS_FILE, MANIFEST_FILE):
            os.replace(folder / (name + ".tmp"), folder / name)     # swap in all at the end

        logger.info("Saved %d vectors (%s, %d dims) to %s", len(self), self.index_type, self.dim, folder)

    @classmethod
    def load(cls, folder, embedding_model):
        """Load a saved store, checking that it is complete and built with the same model."""
        folder = Path(folder)
        if not (folder / MANIFEST_FILE).exists():
            raise FileNotFoundError(f"No index in {folder}. Run the ingest step first.")

        manifest = json.loads((folder / MANIFEST_FILE).read_text())
        if manifest["embedding_model"] != embedding_model:
            raise ValueError(
                f"Index was built with {manifest['embedding_model']} but settings say "
                f"{embedding_model}. Vectors from different models can't be compared - re-run ingest."
            )

        store = cls.__new__(cls)               # make the object without running __init__
        store.dim = manifest["dim"]
        store.index_type = manifest["index_type"]
        store.index = faiss.read_index(str(folder / INDEX_FILE))
        with open(folder / CHUNKS_FILE, encoding="utf-8") as f:
            store.chunks = [Chunk(**json.loads(line)) for line in f]

        if store.index.ntotal != len(store.chunks):          # the coat-check rule
            raise ValueError(f"Index has {store.index.ntotal} vectors but there are "
                             f"{len(store.chunks)} chunks - files are out of sync. Re-run ingest.")
        logger.info("Loaded %d vectors (%s) built %s", len(store), store.index_type, manifest["built_at"])
        return store


# ================================================================ demo

if __name__ == "__main__":
    from chunker import chunk_pages
    from embedder import get_embedder
    from loaders import load_documents
    from settings import get_settings

    settings = get_settings()
    logging.basicConfig(level="INFO", format="%(levelname)-7s %(message)s")

    # 1. load -> chunk -> embed (cached after the first run)
    chunks = chunk_pages(load_documents(settings.docs_dir),
                         settings.chunk_size_tokens, settings.chunk_overlap_tokens)
    embedder = get_embedder()
    vectors = embedder.embed_documents([c.text_for_embedding for c in chunks])

    # 2. build the FAISS store and save it to disk
    store = FaissStore.build(chunks, vectors, settings.faiss_index_type,
                             settings.hnsw_m, settings.hnsw_ef_search)
    store.save(settings.storage_dir, settings.embedding_model)

    # 3. load it back from disk, exactly as the app will
    store = FaissStore.load(settings.storage_dir, settings.embedding_model)

    # 4. search
    for question in ["What does error NC-4031 mean?", "How many sick days do I get?"]:
        print(f'\n"{question}"')
        for hit in store.search(embedder.embed_query(question), k=3):
            c = hit.chunk
            print(f"  {hit.score:.3f}  {c.source} p.{c.page} [{c.status}]  {c.section or '(intro)'}")

    print("\nFiles in storage/:")
    for path in sorted(settings.storage_dir.iterdir()):
        print(f"  {path.name:<24} {path.stat().st_size / 1024:8.1f} KB")