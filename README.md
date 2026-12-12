# Ask the Docs

A production-style **Retrieval-Augmented Generation (RAG)** assistant that answers employees' questions from internal documents, **with citations**, and says *"I don't know"* when the documents don't contain the answer.

> **Q:** How many sick days do I get?
> **A:** Employees receive 12 paid sick days per calendar year [1].
> &nbsp;&nbsp;&nbsp;&nbsp;[1] employee_handbook_2026.pdf, p.1 · 3. Sick leave

It ingests PDFs and Markdown, chunks them by structure, embeds them with OpenAI, stores them in a **FAISS** index, and answers with **hybrid search** (FAISS + BM25, fused with Reciprocal Rank Fusion) and `gpt-4.1-mini`. It's served through a **FastAPI** service with streaming, has a **Streamlit** chat UI, runs in **Docker**, and comes with an **evaluation suite** for retrieval and answer quality.

Built from scratch in plain Python, without LangChain, so every step of the pipeline is visible.

---

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Quick start (local)](#quick-start-local)
- [Run with Docker](#run-with-docker)
- [API](#api)
- [Configuration](#configuration)
- [How it works](#how-it-works)
- [Evaluation](#evaluation)
- [Design decisions](#design-decisions)
- [Limitations and next steps](#limitations-and-next-steps)
- [Troubleshooting](#troubleshooting)

---

## Features

- **Cited answers:** every fact is followed by a source number; each source shows its file, page and section, and the exact passage is one click away in the UI.
- **Honest refusals:** an exact "I don't know based on the available documents." when the answer isn't there, instead of a guess.
- **Hybrid search:** embeddings find meaning ("text messages" → "SMS"); BM25 finds exact identifiers ("NC-4031"); RRF merges them.
- **Current over archived:** document status is tracked from ingestion to the prompt, so the 2026 policy beats the archived 2024 one.
- **Citation validation:** answers citing a source number that wasn't given are flagged.
- **Streaming:** answers appear word by word (Server-Sent Events).
- **Cheap re-ingestion:** embeddings are cached by content hash; only changed text is re-embedded.
- **Safe index updates:** atomic writes, a manifest check against the embedding model, and hot reload in the running API.
- **Observability:** one structured log line per answer (sources, citations, refusal, tokens, cost, latency per stage) and a request id on every HTTP response.
- **Measured quality:** a 27-question evaluation set scores retrieval (Hit@5, Recall@5, MRR) and answers (LLM judge for correctness and faithfulness, refusal accuracy, citations, latency, cost).

---

## Architecture

```mermaid
flowchart LR
    subgraph INGEST["Ingest (offline, when documents change)"]
        D[Documents<br/>PDF + Markdown] --> L[Load and clean<br/>pages, status,<br/>headers removed]
        L --> C[Chunk<br/>by heading,<br/>400 tokens]
        C --> E[Embed<br/>text-embedding-3-small<br/>+ SQLite cache]
        E --> I[(Index on disk<br/>faiss.index<br/>chunks.jsonl)]
    end

    subgraph ASK["Ask (every question)"]
        Q[Question] --> H[Hybrid search<br/>FAISS top 20<br/>+ BM25 top 20<br/>RRF → top 5]
        H --> G[gpt-4.1-mini<br/>cites sources or refuses]
        G --> A[Cited answer<br/>+ tokens, cost, timing]
    end

    I -. loaded at startup .-> H
    UI[Streamlit UI] -- HTTP / SSE --> API[FastAPI<br/>/ask /ask/stream<br/>/health /ingest]
    API --> Q
    API -. /ingest .-> D
```

The UI only talks to the API over HTTP; only the API holds the OpenAI key.

---

## Tech stack

| Purpose | Tool |
| --- | --- |
| Package management | [uv](https://docs.astral.sh/uv/) |
| Embeddings | OpenAI `text-embedding-3-small` (1,536 dimensions) |
| Vector index | [FAISS](https://github.com/facebookresearch/faiss) (HNSW or Flat, inner product on normalized vectors) |
| Keyword search | BM25 ([rank-bm25](https://github.com/dorianbrown/rank_bm25)) |
| Fusion | Reciprocal Rank Fusion (k = 60) |
| LLM | OpenAI `gpt-4.1-mini` (configurable) |
| Tokenizer | [tiktoken](https://github.com/openai/tiktoken) (`cl100k_base`) |
| PDF parsing | [pypdf](https://github.com/py-pdf/pypdf) |
| Configuration | [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) |
| API | [FastAPI](https://fastapi.tiangolo.com/) + Uvicorn |
| UI | [Streamlit](https://streamlit.io/) + httpx |
| Containers | Docker + Docker Compose |

---

## Project structure

```
ask-the-docs/
├── data/
│   ├── docs/                  # the documents the assistant answers from (8 sample files)
│   └── eval_set.json          # 27 test questions with expected sources and reference answers
├── settings.py                # every setting, read from .env and validated at startup
├── loaders.py                 # PDF / Markdown → clean pages with page number, title, status
├── chunker.py                 # pages → token-sized chunks, split at headings, with overlap
├── embedder.py                # text → vectors (OpenAI), with a SQLite cache
├── vector_store.py            # FAISS index + chunk metadata, saved and loaded safely
├── bm25_store.py              # keyword search over the same chunks
├── hybrid.py                  # FAISS + BM25 fused with Reciprocal Rank Fusion
├── generator.py               # prompt, LLM call, streaming, citation checks, cost
├── pipeline.py                # ingest and ask, wired together
├── ingest.py                  # CLI: build the index
├── ask.py                     # CLI: ask a question
├── api.py                     # FastAPI service
├── ui.py                      # Streamlit chat app (talks to the API)
├── evaluate.py                # retrieval + answer evaluation
├── benchmark_faiss.py         # Flat vs HNSW speed and recall benchmark
├── inspect_store.py           # look inside the saved index
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml / uv.lock   # dependencies (managed by uv)
└── .env.example               # copy to .env and add your OpenAI key
```

`storage/` (the index and embedding cache) and `eval_results/` are generated and git-ignored.

---

## Quick start (local)

**Requirements:** Python 3.12, [uv](https://docs.astral.sh/uv/), and an OpenAI API key.

```bash
git clone <your-repo-url> ask-the-docs
cd ask-the-docs
uv sync                                   # install the exact versions in uv.lock
cp .env.example .env                      # then put your OPENAI_API_KEY in .env
```

**1. Build the index**

```bash
uv run python ingest.py
```

```
  8 files -> 10 pages -> 59 chunks
  embeddings: 59 new, 0 from cache (... tokens, $0.0001)
```

**2. Ask from the terminal**

```bash
uv run python ask.py "What does error NC-4031 mean?"
uv run python ask.py "How many sick days do I get?" --show-sources   # every passage given to the model
uv run python ask.py                                                 # interactive loop
```

**3. Run the API and the chat UI** (two terminals)

```bash
uv run uvicorn api:app --port 8000        # API: http://localhost:8000/docs
uv run streamlit run ui.py                # UI:  http://localhost:8501
```

**4. Evaluate**

```bash
uv run python evaluate.py --retrieval-only   # search quality, almost free
uv run python evaluate.py                    # full evaluation, about $0.02
```

---

## Run with Docker

**Requirements:** Docker Desktop (or Docker Engine with Compose), and `.env` with your `OPENAI_API_KEY`.

The image installs dependencies from `pyproject.toml` and `uv.lock`, so make sure they're committed and up to date (`uv lock`). The project needs these packages:

```bash
uv add faiss-cpu fastapi httpx openai pydantic-settings pypdf python-multipart \
       rank-bm25 streamlit tiktoken "uvicorn[standard]"
```

`sentence-transformers` is not used. If it's still in your `pyproject.toml`, remove it (`uv remove sentence-transformers`): it pulls in PyTorch and adds gigabytes to the image.

```bash
docker compose build                          # build the image
docker compose run --rm api python ingest.py  # build the index (stored in a Docker volume)
docker compose up -d                          # start the API and the UI in the background
```

- Chat UI: http://localhost:8501
- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health

**What's in the setup**

- **One image, two services.** `api` runs Uvicorn; `ui` runs Streamlit and reaches the API at `http://api:8000` by service name.
- **The OpenAI key is read from `.env` at runtime** and never copied into the image (`.dockerignore` excludes `.env`). The UI container doesn't receive it at all.
- **The index lives in the `storage` volume**, so it survives restarts and rebuilds.
- **`data/docs` is mounted read-only**, so you can edit documents without rebuilding the image.
- **Health check:** Docker calls `/health` every 15 seconds. The API reports unhealthy until an index exists.
- **Runs as a non-root user**, and the tokenizer vocabulary is downloaded at build time.

**After changing documents**, either re-run ingest and restart the API:

```bash
docker compose run --rm api python ingest.py
docker compose restart api
```

or, with `ADMIN_API_KEY` set in `.env`, rebuild and hot-reload without a restart:

```bash
curl -X POST http://localhost:8000/ingest -H "X-Admin-Key: <your ADMIN_API_KEY>"
```

**Useful commands**

```bash
docker compose ps              # status and health
docker compose logs -f api     # follow the API logs (one line per answer)
docker compose down            # stop (the index volume is kept)
docker compose down -v         # stop and delete the index volume
```

---

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | 200 with chunk count and models when ready; 503 if no index is loaded |
| `POST` | `/ask` | Answer as JSON: text, citations, all sources, tokens, cost, timing |
| `POST` | `/ask/stream` | The same answer as Server-Sent Events: `token` events, then one `done` event (or `error`) |
| `POST` | `/ingest` | Rebuild the index and hot-reload it. Needs the `X-Admin-Key` header; disabled unless `ADMIN_API_KEY` is set |

```bash
curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "Can I use text messages for two-factor login?"}'
```

```json
{
  "answer": "No, SMS codes are not allowed as a second factor for multi-factor authentication [1].",
  "is_refusal": false,
  "citations": [{"number": 1, "source": "security_policy.pdf", "page": 1,
                 "title": "Information Security Policy v3.2",
                 "section": "2. Passwords and multi-factor authentication",
                 "status": "current", "text": "..."}],
  "sources": ["... all 5 passages given to the model ..."],
  "invalid_citations": [],
  "model": "gpt-4.1-mini",
  "usage": {"input_tokens": 897, "output_tokens": 42, "cost_usd": 0.000426},
  "timing": {"retrieval_ms": 210.4, "generation_ms": 1411.0}
}
```

Streaming (`-N` turns off curl's buffering):

```bash
curl -N -X POST http://localhost:8000/ask/stream \
     -H "Content-Type: application/json" \
     -d '{"question": "How many sick days do I get?"}'
```

Status codes: `422` invalid question (blank, missing or over 1,000 characters) · `401` wrong admin key · `403` ingest disabled · `409` ingest already running · `502` OpenAI failed · `503` no index loaded. Every response carries an `X-Request-ID` header that matches the server log line.

---

## Configuration

All settings live in `settings.py`, are validated at startup, and can be overridden in `.env` (or as environment variables) using their name in capitals.

| Setting | Default | Meaning |
| --- | --- | --- |
| `OPENAI_API_KEY` | *(required)* | OpenAI key, used by the API only |
| `ADMIN_API_KEY` | *(unset)* | Enables `POST /ingest` when set |
| `LLM_MODEL` | `gpt-4.1-mini` | Model that writes answers |
| `LLM_TEMPERATURE` | `0.0` | 0 = focused, repeatable answers |
| `LLM_MAX_TOKENS` | `600` | Cap on answer length and cost |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Changing it requires re-running ingest |
| `CHUNK_SIZE_TOKENS` | `400` | Maximum chunk size |
| `CHUNK_OVERLAP_TOKENS` | `60` | Overlap between neighbouring chunks |
| `FAISS_INDEX_TYPE` | `hnsw` | `hnsw` (approximate, fast) or `flat` (exact) |
| `HNSW_M` / `HNSW_EF_SEARCH` | `32` / `64` | HNSW graph links / search effort |
| `CANDIDATES_PER_RETRIEVER` | `20` | Results taken from FAISS and from BM25 before fusion |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `FINAL_TOP_K` | `5` | Passages given to the LLM |
| `MAX_CONTEXT_TOKENS` | `3000` | Token budget for those passages |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `API_URL` | `http://localhost:8000` | Where the UI finds the API (read by `ui.py` only) |

---

## How it works

1. **Load** (`loaders.py`): one loader per file type. PDFs are read page by page; repeated headers and footers (lines on at least 60% of pages, with digits ignored) are removed; text is Unicode-normalized. Each page keeps its file, page number, title and `current`/`archived` status. Broken files are logged and skipped.
2. **Chunk** (`chunker.py`): split at Markdown headings and numbered PDF headings, so each chunk is one topic. Sections over 400 tokens are split at paragraphs, then lines, then sentences, with overlap made of whole lines. Each chunk gets a stable id and its heading path, which is prepended before embedding and indexing (a contextual chunk header).
3. **Embed** (`embedder.py`): `text-embedding-3-small`, in batches of 100, with retries. Vectors are cached in SQLite under a SHA-256 of model name + text, and normalized to length 1.
4. **Index** (`vector_store.py`): FAISS inner-product index (= cosine on normalized vectors). Vectors and chunk metadata are stored in the same order, written atomically, and checked on load against a manifest (embedding model, counts).
5. **Retrieve** (`hybrid.py`): the top 20 from FAISS and the top 20 from BM25 (identifiers like `NC-4031` kept whole), merged with Reciprocal Rank Fusion; the top 5 go to the LLM.
6. **Generate** (`generator.py`): the passages are numbered and labelled CURRENT or ARCHIVED; the system prompt requires citations, an exact refusal phrase, preferring current sources, and treating sources as data rather than instructions. The answer streams back; citations are validated and token cost is computed.

---

## Evaluation

`evaluate.py` runs 27 questions from `data/eval_set.json`: factual (10), exact error codes (4), paraphrases (3), multi-document (3), current-vs-archived conflicts (2) and unanswerable (5, including two traps).

- **Retrieval:** Hit@5, Recall@5 and MRR, for dense-only, BM25-only and hybrid search, broken down by question type.
- **Answers:** correctness and faithfulness (LLM judge with reference answers), a keyword check, citation coverage, made-up citations, wrong and correct refusals, median and p95 latency, and cost.

Each run is saved to `eval_results/` with the settings used, so experiments can be compared:

```bash
FINAL_TOP_K=3 uv run python evaluate.py --retrieval-only
```

**Results** (fill in from your run):

| Retrieval (top 5) | Hit@5 | Recall@5 | MRR |
| --- | --- | --- | --- |
| Dense (FAISS) | | | |
| BM25 | | | |
| Hybrid (RRF) | | | |

| Answers | Result |
| --- | --- |
| Correct (LLM judge) | |
| Faithful to sources | |
| Correctly refused (unanswerable) | / 5 |
| Wrongly refused (answerable) | |
| Median / p95 latency | |
| Cost per answer | about $0.0003 to $0.0004 |

One finding from building the evaluation: on the conflict questions, **every retriever ranks the archived policy above the current one** (it's equally relevant and shorter), so preferring current documents has to happen at generation time, through the status labels and the prompt.

---

## Design decisions

- **FAISS instead of a vector database:** full control over the index type and a real Flat-vs-HNSW benchmark; the store sits behind a small interface, so moving to Qdrant or pgvector means changing one file.
- **Rebuild the index on ingest instead of updating it:** FAISS handles deletes poorly; rebuilding is simple, safe, and cheap thanks to the embedding cache.
- **BM25 rebuilt at startup, not pickled:** it takes milliseconds, stays in sync with FAISS, and avoids loading pickle files.
- **A mini model:** retrieval supplies the facts; the generator mainly needs careful reading and instruction-following.
- **No re-ranker:** a cross-encoder was built and removed: on this corpus it added a large dependency and 100 to 300 ms per query; evaluation shows when it's worth adding back.
- **Fail fast, but start without an index:** bad configuration stops the app at startup; a missing index doesn't, so `/health` can explain it and `/ingest` can fix it.

---

## Limitations and next steps

- **Single-turn:** follow-up questions ("what about annual leave?") aren't rewritten using chat history yet.
- **No authentication or per-user permissions on `/ask`**; production use needs SSO and permission filtering inside retrieval.
- **One API process:** the index and ingest lock live in memory; scaling out needs shared storage and a job queue for ingestion.
- **Small corpus and test set,** written by the same author; real user questions would make the evaluation stronger.
- **Next:** query rewriting, a re-ranker for larger corpora, a vector database, metadata filters (department, date), unit tests in CI, and metrics export.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `openai_api_key Field required` at startup | Add `OPENAI_API_KEY` to `.env` |
| `/health` returns 503, or "No index found" | Run `ingest.py` (locally or with `docker compose run --rm api python ingest.py`) |
| "Index was built with ... but settings say ..." | You changed `EMBEDDING_MODEL`; re-run ingest |
| UI says "Can't reach the API" | Start the API first; outside Docker check `API_URL` |
| `/ingest` returns 403 | Set `ADMIN_API_KEY` in `.env` and restart the API |
| Docker image is very large | Remove `sentence-transformers` from `pyproject.toml` and rebuild |
| Answers ignore a document you just added | Re-run ingest, then restart the API (or use `POST /ingest`) |
