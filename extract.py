"""
Requirements extraction: turn a section of a standard into structured requirements (JSON).

Design (important for safety documents):
  1. Find candidate sentences with a RULE (regex for "shall / must / should").
     -> the requirement text is copied VERBATIM from the document. The LLM never writes it,
        so it cannot hallucinate or "improve" a requirement. Auditors need the exact wording.
  2. Ask the LLM only to CLASSIFY each candidate (functional, safety, ...), using structured output.
     -> classification is the fuzzy part where an LLM actually helps.
  3. Attach the source (document, section, page) to every requirement for traceability.

Run:  python extract.py "Article 10"            (section prefix)
      python extract.py "4.2 Safety-Critical" NASA
"""
import json
import re
import sys

import psycopg
import requests

from ingest import DATABASE_URL
from llm import generate_json

REQUIREMENT_TYPES = ["functional", "safety", "security", "process", "documentation", "verification", "other"]

MODAL = re.compile(r"\b(shall|must|should)\b", re.IGNORECASE)
# Split after ".", ";" or ":" followed by whitespace. Simple on purpose: standards are written in
# fairly regular sentences; a real system would use a proper sentence splitter (e.g. spaCy).
SENTENCE_END = re.compile(r"(?<=[.;:])\s+")
CLASSIFY_BATCH = 8   # candidates per LLM call: small batches keep a 3B model accurate


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text) if s.strip()]


def strength_of(sentence: str) -> str:
    """'shall' / 'must' = mandatory, 'should' = recommendation (standard wording, e.g. ISO/IEC directives)."""
    words = {m.lower() for m in MODAL.findall(sentence)}
    return "mandatory" if words & {"shall", "must"} else "recommended"


def find_candidates(chunks: list[dict]) -> list[dict]:
    """Rule-based step: sentences with a modal verb, with their source. No LLM involved."""
    candidates = []
    seen = set()
    for chunk in chunks:
        sentences = split_sentences(chunk["text"])
        for i, sentence in enumerate(sentences):
            # Chunks are word windows, so the first/last sentence may be cut in half.
            # The 50-word overlap means the complete sentence is usually in the neighbouring chunk.
            if i == 0 and not (sentence[0].isupper() or sentence[0].isdigit() or sentence[0] == "("):
                continue
            if i == len(sentences) - 1 and not sentence.endswith((".", ";", ":")):
                continue
            if not MODAL.search(sentence) or not 20 <= len(sentence) <= 1000:
                continue
            key = sentence.lower()
            if key in seen:            # the overlap between chunks produces exact duplicates
                continue
            seen.add(key)
            candidates.append({
                "text": sentence,
                "strength": strength_of(sentence),
                "source": {"doc": chunk["doc"], "section": chunk["section"], "page": chunk["page"]},
            })
    return candidates


def classify(sentences: list[str]) -> list[str]:
    """LLM step: one type per sentence. Anything invalid or missing falls back to 'other'."""
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences))
    prompt = (
        "Classify each requirement from a technical safety standard into exactly one type:\n"
        "functional (what the system/product must do), safety (hazards, risk, protection of persons),\n"
        "security (cyber, unauthorised access), process (activities an organisation must perform),\n"
        "documentation (records, documents, instructions, marking), verification (testing, review, validation),\n"
        "other.\n\n"
        f"Requirements:\n{numbered}\n\n"
        "Return one item per requirement, using its number as index."
    )
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "index": {"type": "integer"},
                        "type": {"type": "string", "enum": REQUIREMENT_TYPES},
                    },
                    "required": ["index", "type"],
                },
            }
        },
        "required": ["items"],
    }
    types = ["other"] * len(sentences)
    try:
        result = generate_json(prompt, schema, max_tokens=100 + 60 * len(sentences))
    except (ValueError, KeyError, requests.RequestException):   # broken JSON or timeout: keep "other"
        return types
    for item in result.get("items", []):
        index, kind = item.get("index"), item.get("type")
        if isinstance(index, int) and 0 <= index < len(types) and kind in REQUIREMENT_TYPES:
            types[index] = kind
    return types


def extract_requirements(chunks: list[dict]) -> list[dict]:
    candidates = find_candidates(chunks)
    for start in range(0, len(candidates), CLASSIFY_BATCH):
        batch = candidates[start:start + CLASSIFY_BATCH]
        for candidate, kind in zip(batch, classify([c["text"] for c in batch])):
            candidate["type"] = kind
    return [{"id": f"REQ-{n:03d}", **c} for n, c in enumerate(candidates, start=1)]


def section_chunks(conn, section: str, doc: str | None = None) -> list[dict]:
    """All chunks of the first section whose heading starts with `section` (optionally filtered by document)."""
    rows = conn.execute(
        """
        SELECT id, doc, section, page, text FROM chunks
        WHERE section ILIKE %s AND doc ILIKE %s
        ORDER BY id
        """,
        (section + "%", f"%{doc or ''}%"),
    ).fetchall()
    chunks = [{"id": r[0], "doc": r[1], "section": r[2], "page": r[3], "text": r[4]} for r in rows]
    if not chunks:
        return []
    first = (chunks[0]["doc"], chunks[0]["section"])   # several sections can match a prefix: take the first
    return [c for c in chunks if (c["doc"], c["section"]) == first]


def main():
    section = sys.argv[1] if len(sys.argv) > 1 else "Article 10"
    doc = sys.argv[2] if len(sys.argv) > 2 else None
    with psycopg.connect(DATABASE_URL) as conn:
        chunks = section_chunks(conn, section, doc)
    if not chunks:
        print("Section not found.")
        return
    print(json.dumps(extract_requirements(chunks), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
