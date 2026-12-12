"""
loaders.py - reads documents from data/docs/ and turns them into clean pages.

Every file becomes a list of Page objects:
    Page(text="...", source="employee_handbook_2026.pdf", page=2,
         title="Employee Handbook 2026", status="current", file_type="pdf")

Keeping the file name and page number on every page is what makes
citations like [employee_handbook_2026.pdf, p.2] possible later.

Run `uv run python loaders.py` to see what gets loaded.
"""

import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)


# ================================================================ 1. what a loaded page looks like

@dataclass
class Page:
    """One page of one document, plus the facts we need for citations and filtering."""
    text: str
    source: str        # file name, e.g. "security_policy.pdf"
    page: int          # page number, starting at 1 (Markdown files are one page)
    title: str         # human-readable title, e.g. "Information Security Policy"
    status: str        # "current" or "archived"
    file_type: str     # "pdf" or "md"


# ================================================================ 2. cleaning helpers

def clean_text(text):
    """
    Tidy up extracted text without changing its meaning:
      - NFKC turns odd characters into normal ones (e.g. the 'ﬁ' ligature -> 'fi')
      - remove spaces at the end of lines
      - squeeze 3+ blank lines down to one blank line
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[ \t]+\n", "\n", text)          # trailing spaces/tabs before a newline
    text = re.sub(r"\n{3,}", "\n\n", text)          # 3 or more newlines -> exactly 2
    return text.strip()


def detect_status(source, text):
    """
    Is this document archived? A simple rule for our sample files:
    'archived' in the file name, or the word ARCHIVED near the top.
    (In a real company this comes from the document system, e.g. SharePoint metadata.)
    """
    if "archived" in source.lower() or "ARCHIVED" in text[:500]:
        return "archived"
    return "current"


def _pattern(line):
    """'Employee Handbook 2026 · Page 2' -> 'Employee Handbook #### · Page #' (digits ignored)."""
    return re.sub(r"\d+", "#", line.strip())


def remove_repeated_headers_footers(page_texts, edge_lines=2, min_share=0.6):
    """
    Remove lines that repeat at the top or bottom of most pages (headers/footers).

    How: look at the first and last `edge_lines` lines of every page, ignore digits
    (so 'Page 1' and 'Page 2' count as the same line), and count how many pages
    each line appears on. A line found on at least 60% of pages is boilerplate.
    Needs at least 2 pages - with 1 page there is nothing to compare.
    """
    if len(page_texts) < 2:
        return page_texts

    counts = Counter()
    for text in page_texts:
        lines = [l for l in text.splitlines() if l.strip()]
        edges = lines[:edge_lines] + lines[-edge_lines:]
        counts.update({_pattern(l) for l in edges})        # a set: count each line once per page

    threshold = min_share * len(page_texts)
    boilerplate = {pattern for pattern, n in counts.items() if n >= threshold}
    if boilerplate:
        logger.debug("Removing headers/footers: %s", boilerplate)

    cleaned = []
    for text in page_texts:
        kept = [l for l in text.splitlines() if _pattern(l) not in boilerplate]
        cleaned.append("\n".join(kept))
    return cleaned


# ================================================================ 3. one loader per file type

def load_pdf(path):
    """Read a PDF page by page, strip headers/footers, return a list of Pages."""
    reader = PdfReader(path)
    raw_pages = [page.extract_text() or "" for page in reader.pages]
    texts = remove_repeated_headers_footers(raw_pages)

    # Title: from the PDF's own properties if set, otherwise from the file name
    title = (reader.metadata.title if reader.metadata and reader.metadata.title
             else path.stem.replace("_", " ").title())

    full_text = "\n".join(texts)
    status = detect_status(path.name, full_text)

    return [
        Page(text=clean_text(text), source=path.name, page=number,
             title=title, status=status, file_type="pdf")
        for number, text in enumerate(texts, start=1)
    ]


def load_markdown(path):
    """Read a Markdown or text file as a single page. Headings (#) are kept for the chunker."""
    text = path.read_text(encoding="utf-8")

    # Title: the first line starting with "# ", otherwise the file name
    match = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
    title = match.group(1).strip() if match else path.stem.replace("_", " ").title()

    return [Page(text=clean_text(text), source=path.name, page=1, title=title,
                 status=detect_status(path.name, text), file_type="md")]


# Which function handles which file extension
LOADERS = {
    ".pdf": load_pdf,
    ".md": load_markdown,
    ".txt": load_markdown,
}


# ================================================================ 4. load a whole folder

def load_documents(docs_dir):
    """
    Load every supported file in a folder. Returns a flat list of Pages.
    One broken file is logged and skipped - it doesn't stop the others.
    """
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Documents folder not found: {docs_dir}")

    pages = []
    for path in sorted(docs_dir.iterdir()):
        loader = LOADERS.get(path.suffix.lower())
        if loader is None:
            if not path.name.startswith("."):            # ignore hidden files like .DS_Store
                logger.warning("Skipping unsupported file: %s", path.name)
            continue

        try:
            file_pages = loader(path)
        except Exception:
            logger.exception("Failed to load %s - skipping it", path.name)
            continue

        file_pages = [p for p in file_pages if p.text]    # drop empty pages (e.g. scanned images)
        if not file_pages:
            logger.warning("No text found in %s (scanned PDF?) - skipping it", path.name)
            continue

        pages.extend(file_pages)
        logger.info("Loaded %-32s %d page(s)  [%s]", path.name, len(file_pages), file_pages[0].status)

    logger.info("Loaded %d pages from %d files", len(pages), len({p.source for p in pages}))
    return pages


# ================================================================ demo

if __name__ == "__main__":
    from settings import get_settings

    logging.basicConfig(level="INFO", format="%(levelname)-7s %(message)s")
    pages = load_documents(get_settings().docs_dir)

    print("\nEvery page loaded:")
    print(f"  {'source':<32} {'page':>4} {'chars':>6}  {'status':<9} title")
    for p in pages:
        print(f"  {p.source:<32} {p.page:>4} {len(p.text):>6}  {p.status:<9} {p.title}")

    second = next(p for p in pages if p.source == "employee_handbook_2026.pdf" and p.page == 2)
    print("\nStart of employee_handbook_2026.pdf, page 2 (header and footer removed):")
    print("  " + second.text[:250].replace("\n", "\n  ") + " ...")