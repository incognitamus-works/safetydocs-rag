"""
HTTP API for the RAG system.

Run:   uvicorn app:app --reload
Docs:  http://localhost:8000/docs   (Swagger UI, generated automatically from the models below)
"""
from typing import Literal

import psycopg
from fastapi import FastAPI
from pydantic import BaseModel, Field

from ask import answer
from ingest import DATABASE_URL
from search import search

app = FastAPI(title="SafetyDocs RAG")


# ---------- request / response models ----------
# Pydantic validates incoming JSON against these classes. A bad request (missing question,
# k = 500, unknown mode) is rejected with a clear 422 error before our code runs.

class SearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"


class Source(BaseModel):
    id: int
    doc: str
    section: str
    page: int
    text: str


class SearchResponse(BaseModel):
    sources: list[Source]


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]   # sources[0] is [1] in the answer, sources[1] is [2], ...


# ---------- endpoints ----------
# Plain "def" (not "async def"): our database and Ollama calls are blocking,
# so FastAPI runs each request in a worker thread and the server stays responsive.

@app.get("/health")
def health() -> dict:
    with psycopg.connect(DATABASE_URL) as conn:
        chunk_count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return {"status": "ok", "chunks": chunk_count}


@app.post("/search", response_model=SearchResponse)
def search_endpoint(request: SearchRequest):
    """Retrieval only, no LLM: useful for debugging and for evaluation (recall@k)."""
    with psycopg.connect(DATABASE_URL) as conn:
        sources = search(conn, request.question, request.k, request.mode)
    return {"sources": sources}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(request: SearchRequest):
    """Full RAG: retrieve, then generate an answer that cites the sources."""
    with psycopg.connect(DATABASE_URL) as conn:
        return answer(conn, request.question, request.k, request.mode)
