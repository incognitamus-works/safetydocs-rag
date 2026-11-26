"""
The online half of RAG: retrieve chunks, build a grounded prompt, generate an answer with citations.

Run:  python ask.py "Who is responsible for validating off-the-shelf software?"
"""
import sys

import psycopg

from ingest import DATABASE_URL
from llm import generate
from search import search

NOT_FOUND = "Not found in the documents."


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


def answer(conn, question: str, k: int = 5, mode: str = "hybrid") -> dict:
    """Return {"answer": str, "sources": [chunk, ...]} — the sources are what [1], [2], ... refer to."""
    chunks = search(conn, question, k, mode)
    text = generate(build_prompt(question, chunks))
    return {"answer": text, "sources": chunks}


def main():
    question = " ".join(sys.argv[1:]) or input("Question: ")
    with psycopg.connect(DATABASE_URL) as conn:
        result = answer(conn, question)
    print(result["answer"], "\n")
    for number, chunk in enumerate(result["sources"], start=1):
        print(f"[{number}] {chunk['doc']} | {chunk['section']} | page {chunk['page']}")


if __name__ == "__main__":
    main()
