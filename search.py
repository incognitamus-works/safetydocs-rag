"""Retrieval over the chunks table. Thursday adds keyword search and hybrid (RRF)."""
from llm import embed

COLUMNS = "id, doc, section, page, text"


def rows_to_dicts(rows) -> list[dict]:
    return [{"id": r[0], "doc": r[1], "section": r[2], "page": r[3], "text": r[4]} for r in rows]


def vector_search(conn, question: str, k: int = 5) -> list[dict]:
    """Semantic search: the k chunks whose embeddings are closest to the question's embedding.

    `<=>` is pgvector's cosine DISTANCE operator (= 1 - cosine similarity), so smaller is better
    and we sort ascending. Because the ORDER BY matches the HNSW index (vector_cosine_ops),
    Postgres uses the index instead of comparing against every row.
    """
    question_vector = str(embed("search_query: " + question))
    rows = conn.execute(
        f"SELECT {COLUMNS} FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s",
        (question_vector, k),
    ).fetchall()
    return rows_to_dicts(rows)


def keyword_search(conn, question: str, k: int = 5) -> list[dict]:
    """Lexical search with Postgres full-text search.

    plainto_tsquery('english', ...) turns the question into stemmed terms joined with AND
    ("validating software" -> 'valid' & 'softwar') and drops stop words ("who", "is", "the").
    AND is too strict for a natural-language question (every word must appear in the chunk),
    so we replace '&' with '|' (OR) and let ts_rank_cd put chunks with more and closer matches first.
    """
    rows = conn.execute(
        f"""
        WITH q AS (
            SELECT replace(plainto_tsquery('english', %s)::text, '&', '|')::tsquery AS query
        )
        SELECT {COLUMNS}
        FROM chunks, q
        WHERE tsv @@ q.query
        ORDER BY ts_rank_cd(tsv, q.query) DESC
        LIMIT %s
        """,
        (question, k),
    ).fetchall()
    return rows_to_dicts(rows)


def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 5, c: int = 60) -> list[dict]:
    """Merge several ranked lists into one.

    Each chunk gets   score = sum over lists of 1 / (c + rank)   (rank starts at 1).
    - Only the RANK is used, not the raw score: cosine distances and ts_rank values are on
      completely different scales, so they can't be added directly. Ranks can.
    - A chunk that appears in both lists collects two contributions and rises to the top.
    - c = 60 comes from the original RRF paper (Cormack et al., 2009): it flattens the curve
      so rank 1 vs rank 2 matters less, and no single list dominates.
    """
    scores = {}
    chunks_by_id = {}
    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            scores[chunk["id"]] = scores.get(chunk["id"], 0) + 1 / (c + rank)
            chunks_by_id[chunk["id"]] = chunk

    best_ids = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)[:k]
    return [chunks_by_id[chunk_id] for chunk_id in best_ids]


def hybrid_search(conn, question: str, k: int = 5, candidates: int = 20) -> list[dict]:
    """Run both searches, take `candidates` results from each, fuse them with RRF, keep top k."""
    vector_results = vector_search(conn, question, candidates)
    keyword_results = keyword_search(conn, question, candidates)
    return reciprocal_rank_fusion([vector_results, keyword_results], k)


SEARCH_MODES = {"vector": vector_search, "keyword": keyword_search, "hybrid": hybrid_search}


def search(conn, question: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
    return SEARCH_MODES[mode](conn, question, k)
