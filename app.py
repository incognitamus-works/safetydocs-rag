"""
HTTP API for the RAG system.

Run:   uvicorn app:app --reload
Docs:  http://localhost:8000/docs   (Swagger UI, generated automatically from the models below)
"""
from pathlib import Path
from typing import Literal

import psycopg
import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import run_agent
from ask import answer
from extract import extract_requirements, section_chunks
from ingest import DATABASE_URL
from search import search

app = FastAPI(title="SafetyDocs RAG")


@app.exception_handler(requests.RequestException)
def ollama_unavailable(request: Request, exc: requests.RequestException) -> JSONResponse:
    """Ollama down or timed out -> clean 503 instead of a raw 500 with a stack trace.

    503 Service Unavailable tells the client "a dependency is down, try again later",
    which is different from 500 (a bug in our code). One handler covers every endpoint.
    """
    return JSONResponse(status_code=503, content={"detail": "The language model service (Ollama) is unavailable. Try again later."})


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


class RequirementsRequest(BaseModel):
    section: str = Field(min_length=1, max_length=200, description="Section heading prefix, e.g. 'Article 10' or '1.2.6.'")
    doc: str | None = Field(default=None, description="Optional document filter, e.g. 'EU', 'FDA', 'NASA'")


class SourceRef(BaseModel):
    doc: str
    section: str
    page: int


class Requirement(BaseModel):
    id: str
    text: str                                    # verbatim from the document
    type: str                                    # functional / safety / security / process / ...
    strength: Literal["mandatory", "recommended"]
    source: SourceRef


class RequirementsResponse(BaseModel):
    requirements: list[Requirement]


class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class AgentResponse(BaseModel):
    answer: str
    tool: str
    sources: list[Source]
    requirements: list[Requirement]
    trace: list[str]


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


@app.post("/requirements", response_model=RequirementsResponse)
def requirements_endpoint(request: RequirementsRequest):
    """Extract shall/must/should requirements from one section as structured JSON."""
    with psycopg.connect(DATABASE_URL) as conn:
        chunks = section_chunks(conn, request.section, request.doc)
    if not chunks:
        raise HTTPException(status_code=404, detail="Section not found")
    return {"requirements": extract_requirements(chunks)}


@app.post("/agent", response_model=AgentResponse)
def agent_endpoint(request: AgentRequest):
    """Agentic RAG: the LLM picks a tool, checks the retrieved chunks and re-queries (max 3 attempts)."""
    return run_agent(request.question)


# ---------- web UI ----------
# Serves static/index.html at "/". Mounted LAST: FastAPI checks routes in order, so /ask, /docs, ...
# above still win, and anything else falls through to the static files.
# html=True means "/" returns index.html. Same origin as the API, so the page needs no CORS setup.
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="ui")
