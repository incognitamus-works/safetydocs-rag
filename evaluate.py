"""
Retrieval evaluation: does the right chunk show up in the top k results?

Each case in eval_set.json is a question plus the source that answers it (document + section).
We do NOT judge the LLM's answer here, only retrieval: if retrieval misses the right chunk,
the LLM cannot answer correctly anyway ("garbage in, garbage out").

Metrics:
  recall@k  = fraction of questions where the expected section is among the top k chunks
  MRR       = mean reciprocal rank: 1/rank of the first correct chunk (0 if missing). Rewards rank 1.

Run:  python evaluate.py            (compares vector, keyword and hybrid at k = 1, 3, 5)
"""
import json

import psycopg

from ingest import DATABASE_URL
from search import search

K_VALUES = [1, 3, 5]
MODES = ["vector", "keyword", "hybrid"]


def load_cases(path: str = "eval_set.json") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def is_match(chunk: dict, case: dict) -> bool:
    """A retrieved chunk is correct if it comes from the expected document and section."""
    return case["doc"] in chunk["doc"] and chunk["section"].startswith(case["section"])


def first_hit_rank(chunks: list[dict], case: dict) -> int | None:
    """Rank (1-based) of the first correct chunk, or None if no retrieved chunk is correct."""
    for rank, chunk in enumerate(chunks, start=1):
        if is_match(chunk, case):
            return rank
    return None


def score(ranks: list[int | None], k: int) -> dict:
    """recall@k and MRR@k from the first-hit rank of every question."""
    hits = [r for r in ranks if r is not None and r <= k]
    recall = len(hits) / len(ranks)
    mrr = sum(1 / r for r in hits) / len(ranks)
    return {"recall": recall, "mrr": mrr}


def main():
    cases = load_cases()
    max_k = max(K_VALUES)
    print(f"{len(cases)} questions\n")
    print(f"{'mode':<8} " + "  ".join(f"recall@{k}" for k in K_VALUES) + f"  MRR@{max_k}")

    misses = {}
    with psycopg.connect(DATABASE_URL) as conn:
        for mode in MODES:
            # Search once with the largest k; smaller k is just a prefix of the same ranking.
            ranks = [first_hit_rank(search(conn, c["question"], max_k, mode), c) for c in cases]
            row = "  ".join(f"{score(ranks, k)['recall']:>8.2f}" for k in K_VALUES)
            print(f"{mode:<8} {row}  {score(ranks, max_k)['mrr']:>6.2f}")
            misses[mode] = [c["question"] for c, r in zip(cases, ranks) if r is None]

    print(f"\nMissed by hybrid (not in top {max_k}):")
    for question in misses["hybrid"] or ["(none)"]:
        print("  -", question)


if __name__ == "__main__":
    main()
