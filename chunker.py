"""
chunker.py - splits pages into chunks small enough to embed and to fit in the LLM prompt.

Strategy ("structure-aware" chunking):
  1. Split each page into SECTIONS using its headings
       Markdown:  # Title / ## Section / ### Sub-section
       PDF:       numbered headings like "6. Remote work"
  2. A section that fits in CHUNK_SIZE_TOKENS becomes ONE chunk.
     (So "NC-4031" and "NC-4032" end up in separate, focused chunks.)
  3. A section that is too big is split at paragraph, then line boundaries,
     with CHUNK_OVERLAP_TOKENS of overlap between neighbouring chunks.
  4. Every chunk remembers where it came from: file, page, section path.

Run:
    uv run python chunker.py                    # chunk all documents with the settings
    uv run python chunker.py --size 80          # tiny chunks, to SEE splitting + overlap
"""

import re
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from loaders import Page


# ================================================================ 1. counting tokens

@lru_cache
def get_encoder():
    """
    The tokenizer used by OpenAI's text-embedding-3.
    The first call downloads a small file (~1.7 MB) and caches it on disk.
    """
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text):
    return len(get_encoder().encode(text))


# ================================================================ 2. what a chunk looks like

@dataclass
class Chunk:
    chunk_id: str      # stable and unique, e.g. "api_error_codes.md#p1#c9"
    text: str          # the chunk's own content
    source: str        # file name
    page: int          # page number (for citations)
    title: str         # document title
    section: str       # heading path, e.g. "4xxx: Rate limit and token errors > NC-4031: Access token expired"
    status: str        # "current" or "archived"
    token_count: int

    @property
    def text_for_embedding(self):
        """
        The chunk text WITH its document title and section on top.
        A chunk like "Fix: refresh the token..." doesn't say which error it's about;
        the header puts that context back. Used for embeddings and keyword search.
        """
        header = self.title + (f" > {self.section}" if self.section else "")
        return f"{header}\n\n{self.text}"


# ================================================================ 3. splitting a page into sections

MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")              # "## NC-4031: Access token expired"
PDF_HEADING = re.compile(r"^\d{1,2}\.\s+[A-Z][^.]{0,60}$")       # "6. Remote work"


def split_into_sections(page):
    """
    Return a list of (section_path, body_text) for one page.
    The section path keeps the chain of parent headings, e.g.
    "4xxx: Rate limit and token errors > NC-4031: Access token expired".
    """
    sections = []
    heading_stack = []          # current chain of headings: [(level, text), ...]
    current_lines = []
    has_content = False         # has the current section got any text besides its heading?

    def close_section():
        if has_content:                                  # skip headings with nothing under them
            path = " > ".join(text for _, text in heading_stack)
            sections.append((path, "\n".join(current_lines).strip()))

    for line in page.text.splitlines():
        level, heading = None, None

        md = MARKDOWN_HEADING.match(line)
        if page.file_type == "md" and md:
            level, heading = len(md.group(1)), md.group(2).strip()
        elif page.file_type == "pdf" and PDF_HEADING.match(line.strip()):
            level, heading = 2, line.strip()

        if heading is None:
            current_lines.append(line)                   # normal line: belongs to the current section
            has_content = has_content or bool(line.strip())
            continue

        close_section()                                  # a new heading ends the previous section
        current_lines = [line]                           # keep the heading line in the chunk text too
        has_content = False
        if level == 1:
            heading_stack = []                           # the document title isn't part of the path
        else:
            # drop headings at the same or a deeper level, then add this one
            heading_stack = [(l, t) for l, t in heading_stack if l < level] + [(level, heading)]

    close_section()
    return sections


# ================================================================ 4. splitting a section that is too big

def split_by_tokens(text, max_tokens):
    """Last resort for one huge paragraph or line: cut it every max_tokens tokens."""
    encoder = get_encoder()
    tokens = encoder.encode(text)
    return [encoder.decode(tokens[i:i + max_tokens]) for i in range(0, len(tokens), max_tokens)]


def _take_from_end(parts, joiner, overlap):
    """Join as many parts from the END as fit in `overlap` tokens."""
    kept = []
    for part in reversed(parts):
        if count_tokens(joiner.join([part] + kept)) > overlap:
            break
        kept.insert(0, part)
    return joiner.join(kept).strip()


def overlap_tail(text, overlap):
    """
    The end of a chunk to repeat at the start of the next one.
    Uses whole lines if they fit in `overlap` tokens, otherwise whole sentences,
    so the overlap never starts half-way through a word or a table row.
    """
    if overlap == 0:
        return ""
    tail = _take_from_end(text.splitlines(), "\n", overlap)
    if not tail:
        sentences = re.split(r"(?<=[.!?])\s+", text)        # split after . ! or ?
        tail = _take_from_end(sentences, " ", overlap)
    return tail


def pack_pieces(text, chunk_size, overlap):
    """
    Split text into chunks of at most chunk_size tokens.
    Prefers to cut between paragraphs, then between lines, and only cuts
    inside a line if a single line is too long. Neighbouring chunks share
    up to `overlap` tokens so a sentence near a boundary isn't lost.
    """
    if count_tokens(text) <= chunk_size:
        return [text]

    # Break into the biggest natural pieces that each fit.
    # Each piece remembers how to join it to the previous one:
    # a blank line between paragraphs, a single newline between lines
    # (so table rows stay on consecutive lines).
    pieces = []
    for paragraph in text.split("\n\n"):
        if count_tokens(paragraph) <= chunk_size:
            pieces.append((paragraph, "\n\n"))
            continue
        for line in paragraph.splitlines():
            if count_tokens(line) <= chunk_size:
                pieces.append((line, "\n"))
            else:
                pieces.extend((part, " ") for part in split_by_tokens(line, chunk_size - overlap))

    # Pack pieces into chunks, carrying the overlap forward
    chunks, current = [], ""
    for piece, joiner in pieces:
        candidate = f"{current}{joiner}{piece}" if current else piece
        if count_tokens(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        tail = overlap_tail(current, overlap)
        current = f"{tail}{joiner}{piece}" if tail else piece
        if count_tokens(current) > chunk_size:     # overlap + piece too big: start fresh
            current = piece
    if current:
        chunks.append(current)
    return chunks


# ================================================================ 5. the main function

def chunk_pages(pages, chunk_size=400, overlap=60):
    """Turn a list of Pages into a list of Chunks."""
    chunks = []
    for page in pages:
        index = 0                                         # chunk number within this page
        for section, body in split_into_sections(page):
            for text in pack_pieces(body, chunk_size, overlap):
                chunks.append(Chunk(
                    chunk_id=f"{page.source}#p{page.page}#c{index}",
                    text=text.strip(),
                    source=page.source,
                    page=page.page,
                    title=page.title,
                    section=section,
                    status=page.status,
                    token_count=count_tokens(text),
                ))
                index += 1
    return chunks


# ================================================================ demo

if __name__ == "__main__":
    import argparse
    from collections import Counter

    from loaders import load_documents
    from settings import get_settings

    settings = get_settings()
    parser = argparse.ArgumentParser(description="Chunk the documents and show the result.")
    parser.add_argument("--size", type=int, default=settings.chunk_size_tokens)
    parser.add_argument("--overlap", type=int, default=settings.chunk_overlap_tokens)
    args = parser.parse_args()

    pages = load_documents(settings.docs_dir)
    print('pages -- ' , pages)
    
    chunks = chunk_pages(pages, args.size, args.overlap)

    sizes = [c.token_count for c in chunks]
    print(f"{len(pages)} pages -> {len(chunks)} chunks "
          f"(size {args.size}, overlap {args.overlap} tokens)")
    print(f"Tokens per chunk: smallest {min(sizes)}, largest {max(sizes)}, "
          f"average {sum(sizes) / len(sizes):.0f}\n")

    per_file = Counter(c.source for c in chunks)
    for source, n in per_file.items():
        print(f"  {source:<32} {n:>3} chunks")

    example = next(c for c in chunks if "NC-4031" in c.section)
    print(f"\nExample chunk: {example.chunk_id}  ({example.token_count} tokens)")
    print(f"  section : {example.section}")
    print("  text sent to the embedding model:\n")
    print("    " + example.text_for_embedding.replace("\n", "\n    "))