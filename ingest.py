"""
Ingestion (the offline half of RAG):
  PDF -> text per page -> remove headers/footers -> split by section headings
      -> split long sections into overlapping word windows (chunks)
      -> embed each chunk -> store in Postgres (pgvector).

Run:  python ingest.py
"""
import os
import re
from collections import Counter

import psycopg
from pypdf import PdfReader

from llm import embed_many

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")

# file in data/  ->  human-readable title used in citations
DOCUMENTS = {
    "fda_software_validation.pdf": "FDA General Principles of Software Validation",
    "eu_machinery_2023_1230.pdf": "EU Machinery Regulation 2023/1230",
    "nasa_std_8739_8b.pdf": "NASA-STD-8739.8B Software Assurance and Software Safety",
}

MAX_WORDS = 250      # chunk size (~330 tokens): small enough to be specific, big enough for context
OVERLAP_WORDS = 50   # words repeated between neighbouring chunks, so a sentence cut at a border is not lost
MIN_WORDS = 20       # drop tiny chunks (empty headings, table-of-contents fragments)

# A heading is a whole line that looks like one of:
#   "SECTION 3.  CONTEXT ..."   (FDA)
#   "Article 31" / "ANNEX III"  (EU; the title is on the next line)
#   "4.2  Software Safety"      (numbered with at least one dot: 3.1, 4.2.1, 1.2.1.)
HEADING = re.compile(r"^(SECTION \d+\.?|Article \d+|ANNEX [IVX]+|\d+(?:\.\d+)+\.?)\s*(.*)$")


# ---------- 1. PDF -> clean page texts ----------

def read_pages(path: str) -> list[str]:
    """Return the text of every page. Non-breaking spaces become normal spaces."""
    reader = PdfReader(path)
    return [(page.extract_text() or "").replace("\xa0", " ") for page in reader.pages]


def remove_headers_footers(pages: list[str]) -> list[str]:
    """Drop lines that repeat on more than half of the pages (running headers/footers).

    Digits are replaced by '#' before counting, so "9 of 70" and "10 of 70" count as the same line.
    """
    def key(line: str) -> str:
        return re.sub(r"\d+", "#", line.strip())

    counts = Counter()
    for page in pages:
        counts.update({key(line) for line in page.splitlines()})   # a set: count each line once per page

    limit = len(pages) / 2
    cleaned = []
    for page in pages:
        kept = [line for line in page.splitlines() if counts[key(line)] <= limit]
        cleaned.append("\n".join(kept))
    return cleaned


# ---------- 2. pages -> sections ----------

def heading_of(line: str) -> tuple[str, str] | None:
    """If the line is a section heading return (number, title), otherwise None."""
    match = HEADING.match(line)
    if not match:
        return None
    number, title = match.group(1), match.group(2).strip()

    if "...." in title:                       # table-of-contents line "3.1 Definitions ....... 5"
        return None
    if number[0].isdigit():                   # rules for numbered headings like "4.2 Title"
        if len(title) < 3 or not title[0].isupper():     # "22.5.2014, p. 62)." or "7150.2" or "8739.8 A"
            return None
        if len(title) > 80 or " shall " in title or title.endswith((".", ":", ",", ";")):
            return None                                   # it is a sentence/requirement, not a heading
    elif title:                               # "Article 20(3) cannot be applied" -> a reference, not a heading
        return None
    return number, title


def split_into_sections(pages: list[str]) -> list[dict]:
    """Walk through all lines; start a new section at each heading.

    Each section keeps its words together with the page each word came from,
    so every chunk can later say on which page it starts.
    """
    sections = [{"section": "Front matter", "words": []}]
    waiting_for_title = False   # EU: "Article 31" line, title comes on the next line

    for page_number, page in enumerate(pages, start=1):
        for line in page.splitlines():
            line = line.strip()
            if not line:
                continue

            if waiting_for_title and len(line) < 90:
                sections[-1]["section"] += " " + line
                waiting_for_title = False
                continue
            waiting_for_title = False

            heading = heading_of(line)
            if heading:
                number, title = heading
                sections.append({"section": f"{number} {title}".strip(), "words": []})
                waiting_for_title = not title
            else:
                sections[-1]["words"].extend((word, page_number) for word in line.split())
    return sections


# ---------- 3. sections -> chunks ----------

def chunk_section(section: dict) -> list[dict]:
    """Split one section into overlapping windows of MAX_WORDS words."""
    words = section["words"]
    chunks = []
    step = MAX_WORDS - OVERLAP_WORDS
    for start in range(0, len(words), step):
        window = words[start:start + MAX_WORDS]
        if len(window) >= MIN_WORDS:
            chunks.append({
                "section": section["section"],
                "page": window[0][1],                        # page of the first word
                "text": " ".join(word for word, _ in window),
            })
        if start + MAX_WORDS >= len(words):                 # this window reached the end
            break
    return chunks


def chunk_pdf(path: str) -> list[dict]:
    pages = remove_headers_footers(read_pages(path))
    chunks = []
    for section in split_into_sections(pages):
        chunks.extend(chunk_section(section))
    return chunks


# ---------- 4. embed + store ----------

def store(conn, title: str, chunks: list[dict], batch_size: int = 16) -> None:
    """Embed chunks in batches and insert them. Re-running replaces the document's old rows."""
    conn.execute("DELETE FROM chunks WHERE doc = %s", (title,))
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        # The document title and section are prepended to the embedded text (not to the stored text):
        # a chunk saying "the manufacturer shall ..." then still "knows" which regulation and section it is from.
        texts = [f"search_document: {title} | {c['section']}\n{c['text']}" for c in batch]
        vectors = embed_many(texts)
        for chunk, vector in zip(batch, vectors):
            conn.execute(
                "INSERT INTO chunks (doc, section, page, text, embedding) VALUES (%s, %s, %s, %s, %s::vector)",
                (title, chunk["section"], chunk["page"], chunk["text"], str(vector)),
            )
        print(f"  embedded {min(i + batch_size, len(chunks))}/{len(chunks)}", end="\r")
    print()


def main():
    with psycopg.connect(DATABASE_URL) as conn:   # commits automatically at the end of the "with" block
        for filename, title in DOCUMENTS.items():
            chunks = chunk_pdf(os.path.join("data", filename))
            print(f"{title}: {len(chunks)} chunks")
            store(conn, title, chunks)


if __name__ == "__main__":
    main()
