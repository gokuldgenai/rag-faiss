"""
bm25_store.py - classic KEYWORD search (BM25) over the same chunks FAISS uses.

Why do we need it? Embeddings search by meaning, which is great for
"my token stopped working after an hour" but weak for exact codes like
"NC-4031" - to an embedding model all the error-code sections look alike.
BM25 matches the exact words, and rare words (like "nc-4031") count the most.

    bm25 = BM25Store(chunks)
    hits = bm25.search("What does NC-4031 mean?", k=5)    # -> [Hit(chunk, score), ...]

Nothing is saved to disk: building BM25 for thousands of chunks takes
milliseconds, so we simply rebuild it from chunks.jsonl when the app starts.

Run `uv run python bm25_store.py` to try it.
"""

import re

from rank_bm25 import BM25Okapi

from vector_store import Hit

# Very common words that carry no meaning for search. BM25 already gives them
# low weight, but removing them keeps the scores cleaner.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or", "should",
    "that", "the", "this", "to", "was", "what", "when", "where", "which", "who", "why",
    "will", "with", "you", "your",
}

# A "word" = letters/digits, optionally joined by - _ . (so NC-4031, X-RateLimit-Remaining,
# gpt-4.1-mini and v2 each stay ONE word instead of being chopped up)
WORD = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def tokenize(text):
    """
    Turn text into a list of search words.
      "What does error NC-4031 mean?"  ->  ['error', 'nc-4031', 'nc', '4031', 'mean']

    Joined words are kept whole AND split into their parts, so a search for
    "4031" or "NC 4031" still finds "NC-4031".
    """
    tokens = []
    for word in WORD.findall(text.lower()):
        if word in STOPWORDS:
            continue
        tokens.append(word)
        parts = re.split(r"[-_.]", word)
        if len(parts) > 1:
            tokens.extend(p for p in parts if p and p not in STOPWORDS)
    return tokens


class BM25Store:

    def __init__(self, chunks):
        if not chunks:
            raise ValueError("BM25Store needs at least one chunk")
        self.chunks = list(chunks)
        # Same text as the embeddings: the title + section header + chunk text,
        # so a chunk can be found by words that appear only in its heading.
        corpus = [tokenize(c.text_for_embedding) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus)            # k1=1.5, b=0.75 by default

    def search(self, query, k=5):
        """Return up to k chunks with the highest BM25 score. Chunks sharing no words are left out."""
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)              # one score per chunk
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [Hit(chunk=self.chunks[i], score=float(scores[i])) for i in best if scores[i] > 0]

    def __len__(self):
        return len(self.chunks)


# ================================================================ demo

if __name__ == "__main__":
    from chunker import chunk_pages
    from loaders import load_documents
    from settings import get_settings

    settings = get_settings()
    chunks = chunk_pages(load_documents(settings.docs_dir),
                         settings.chunk_size_tokens, settings.chunk_overlap_tokens)
    bm25 = BM25Store(chunks)

    print('tokenize("What does error NC-4031 mean?") ->', tokenize("What does error NC-4031 mean?"))
    for question in ["What does error NC-4031 mean?",
                     "X-RateLimit-Remaining header",
                     "my access token stopped working after an hour"]:
        print(f'\n"{question}"')
        hits = bm25.search(question, k=3)
        if not hits:
            print("  (no chunk shares a word with this question)")
        for hit in hits:
            c = hit.chunk
            print(f"  {hit.score:6.2f}  {c.source} p.{c.page}  {c.section or '(intro)'}")