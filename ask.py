"""
The online half of RAG: retrieve chunks, build a grounded prompt, generate an answer with citations.

Run:  python ask.py "Who is responsible for validating off-the-shelf software?"
"""
import re
import sys

import psycopg

from ingest import DATABASE_URL
from llm import generate
from search import search

NOT_FOUND = "Not found in the documents."
UNCITED = ("The model's answer did not cite the sources, so it was rejected. "
           "The retrieved sources are listed below.")

CITATION = re.compile(r"\[(\d+)\]")   # matches [1], [2], ... and captures the number
CITATION_REMINDER = (
    "\n\nIMPORTANT: your answer MUST cite the sources above by number, like [1] or [2], "
    "right after each statement they support. Only use numbers of sources listed above. "
    f'If the sources do not contain the answer, reply exactly: "{NOT_FOUND}"'
)


def build_prompt(question: str, chunks: list[dict]) -> str:
    lines = [
        "Answer the question using ONLY the sources below.",
        "The sources may use different words than the question; that is fine.",
        "Cite sources like [1], [2]. If the answer is not in the sources,",
        f'reply exactly: "{NOT_FOUND}"',
        "",
    ]
    for number, chunk in enumerate(chunks, start=1):
        lines.append(f"[{number}] {chunk['doc']}, section {chunk['section']}, page {chunk['page']}")
        lines.append(chunk["text"])
        lines.append("")
    lines.append(f"Question: {question}")
    return "\n".join(lines)


def is_not_found(text: str) -> bool:
    """The model refused as instructed. Checks the START only: a cited answer may contain
    the words "not found in the documents" in the middle and must not be mistaken for a refusal."""
    cleaned = text.strip().strip('"').lower()
    return cleaned.startswith(NOT_FOUND.lower().rstrip("."))


def has_valid_citations(text: str, source_count: int) -> bool:
    """True if the text cites at least one source, and every cited number exists.

    "[7]" when only 5 sources were given is a made-up citation, which is worse than none:
    it looks traceable but points nowhere.
    """
    numbers = [int(n) for n in CITATION.findall(text)]
    return len(numbers) > 0 and all(1 <= n <= source_count for n in numbers)


def generate_cited(question: str, chunks: list[dict]) -> str:
    """Generate an answer and reject it unless it cites the sources correctly.

    1. Normal prompt. "Not found" or a correctly cited answer is accepted.
    2. Otherwise retry ONCE with a stronger instruction. The prompt must change: at temperature 0
       the same prompt gives the same answer, so a plain retry would be useless.
    3. Still no valid citations -> reject: return UNCITED instead of an untraceable answer.
    """
    prompt = build_prompt(question, chunks)
    for attempt_prompt in (prompt, prompt + CITATION_REMINDER):
        text = generate(attempt_prompt)
        if is_not_found(text):
            return NOT_FOUND
        if has_valid_citations(text, len(chunks)):
            return text
    return UNCITED


def answer(conn, question: str, k: int = 5, mode: str = "hybrid") -> dict:
    """Return {"answer": str, "sources": [chunk, ...]} — the sources are what [1], [2], ... refer to."""
    chunks = search(conn, question, k, mode)
    return {"answer": generate_cited(question, chunks), "sources": chunks}


def main():
    question = " ".join(sys.argv[1:]) or input("Question: ")
    with psycopg.connect(DATABASE_URL) as conn:
        result = answer(conn, question)
    print(result["answer"], "\n")
    for number, chunk in enumerate(result["sources"], start=1):
        print(f"[{number}] {chunk['doc']} | {chunk['section']} | page {chunk['page']}")


if __name__ == "__main__":
    main()
