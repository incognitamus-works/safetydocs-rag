"""
Agentic RAG with LangGraph.

Plain RAG always does: retrieve once -> answer. That fails when the first search returns the wrong
chunks. This agent adds three decisions made by the LLM:
  1. ROUTE:  which tool fits the request?  search_documents (answer a question)
                                           or extract_requirements (list shall/must requirements)
  2. GRADE:  are the retrieved chunks actually relevant? (self-check)
  3. RETRY:  if not, rewrite the search query and search again, at most MAX_ATTEMPTS times,
             then reply "not found" instead of guessing.

The graph:

    route -> retrieve -> grade --(relevant)--> answer | extract -> END
                ^          |
                |      (not relevant, attempts left: grader rewrote the query)
                +----------+
                           |
                     (no attempts left) -> not_found -> END

Why LangGraph and not a while-loop? For a few nodes a loop would work too. LangGraph gives an explicit,
inspectable state machine: every step is a node, every decision an edge, the state is typed,
there is a recursion limit, and it scales to more tools, human-in-the-loop and checkpointing.

Run:  python agent.py "When must a machine have an emergency stop?"
      python agent.py "Extract the requirements about power supply failure"
"""
import sys
from typing import Literal, TypedDict

import psycopg
import requests
from langgraph.graph import END, StateGraph

from ask import NOT_FOUND, UNCITED, generate_cited
from extract import extract_requirements
from ingest import DATABASE_URL
from llm import generate_json
from search import search

MAX_ATTEMPTS = 3   # retrieval attempts before giving up
TOP_K = 5
TOOLS = ["search_documents", "extract_requirements"]


class AgentState(TypedDict, total=False):
    question: str          # the user's original request (never changed)
    tool: str              # "search_documents" or "extract_requirements"
    query: str             # current search query (rewritten on retries)
    attempts: int          # how many times we searched
    chunks: list[dict]     # chunks from the latest search
    relevant: list[dict]   # chunks the grader kept
    answer: str
    requirements: list[dict]
    trace: list[str]       # human-readable log of the agent's decisions (debugging / demo)


# ---------- nodes: each takes the state and returns only the fields it changes ----------

def route(state: AgentState) -> dict:
    """LLM decides which tool to use and writes a search query."""
    prompt = (
        "You are a router for a system over technical safety documents.\n"
        "Tools:\n"
        "- search_documents: answer a question about the documents.\n"
        "- extract_requirements: list the requirements (shall/must statements) on a topic.\n\n"
        f"Request: {state['question']}\n\n"
        "Pick the tool and write a short search query (keywords) to find the relevant section."
    )
    schema = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": TOOLS},
            "query": {"type": "string"},
        },
        "required": ["tool", "query"],
    }
    try:
        decision = generate_json(prompt, schema)
        tool, query = decision["tool"], decision["query"].strip()
    except (ValueError, KeyError, requests.RequestException):
        # Broken JSON, Ollama down or timed out: fall back to plain question answering.
        tool, query = "search_documents", ""
    if tool not in TOOLS:
        tool = "search_documents"
    query = query or state["question"]       # never search with an empty query
    return {"tool": tool, "query": query, "attempts": 0,
            "trace": [f"route: tool={tool}, query='{query}'"]}


def retrieve(state: AgentState) -> dict:
    with psycopg.connect(DATABASE_URL) as conn:
        chunks = search(conn, state["query"], TOP_K, "hybrid")
    attempts = state["attempts"] + 1
    return {"chunks": chunks, "attempts": attempts,
            "trace": state["trace"] + [f"retrieve #{attempts}: {len(chunks)} chunks for '{state['query']}'"]}


def grade(state: AgentState) -> dict:
    """Self-check: the LLM marks which chunks help with the request, and suggests a better query."""
    listing = "\n\n".join(
        f"[{i}] {c['doc']}, section {c['section']}\n{c['text'][:600]}" for i, c in enumerate(state["chunks"])
    )
    prompt = (
        f"Request: {state['question']}\n\n"
        f"Retrieved chunks:\n{listing}\n\n"
        "Which chunks contain information that helps with the request? Return their numbers "
        "(empty list if none). Also write a different, better search query in case none are relevant."
    )
    schema = {
        "type": "object",
        "properties": {
            "relevant": {"type": "array", "items": {"type": "integer"}},
            "better_query": {"type": "string"},
        },
        "required": ["relevant", "better_query"],
    }
    try:
        result = generate_json(prompt, schema)
    except (ValueError, KeyError, requests.RequestException):
        # Broken JSON, Ollama down or timed out: fail open, keep all chunks (behave like plain RAG).
        result = {"relevant": list(range(len(state["chunks"]))), "better_query": ""}
    count = len(state["chunks"])
    indices = sorted({i for i in result.get("relevant", []) if isinstance(i, int) and 0 <= i < count})
    relevant = [state["chunks"][i] for i in indices]
    better = (result.get("better_query") or "").strip()
    return {"relevant": relevant,
            "query": better if better and not relevant else state["query"],
            "trace": state["trace"] + [f"grade: {len(relevant)}/{count} relevant"]}


def answer(state: AgentState) -> dict:
    """Same citation check as /ask: an answer without valid [n] citations is retried once, then rejected."""
    text = generate_cited(state["question"], state["relevant"])
    if text == UNCITED:
        step = "answer: rejected, no valid citations after retry"
    elif text == NOT_FOUND:
        step = "answer: model found no answer in the kept chunks"
    else:
        step = "answer: generated with citations"
    return {"answer": text, "trace": state["trace"] + [step]}


def extract(state: AgentState) -> dict:
    requirements = extract_requirements(state["relevant"])
    return {"requirements": requirements, "answer": f"Extracted {len(requirements)} requirements.",
            "trace": state["trace"] + [f"extract: {len(requirements)} requirements"]}


def not_found(state: AgentState) -> dict:
    return {"answer": NOT_FOUND, "relevant": [],
            "trace": state["trace"] + [f"not_found: gave up after {state['attempts']} attempts"]}


# ---------- conditional edge: a plain Python function that picks the next node ----------

def after_grade(state: AgentState) -> Literal["answer", "extract", "retrieve", "not_found"]:
    if state["relevant"]:
        return "extract" if state["tool"] == "extract_requirements" else "answer"
    if state["attempts"] < MAX_ATTEMPTS:
        return "retrieve"          # the grader already put a rewritten query into the state
    return "not_found"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("route", route)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("answer", answer)
    graph.add_node("extract", extract)
    graph.add_node("not_found", not_found)

    graph.set_entry_point("route")
    graph.add_edge("route", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade)
    graph.add_edge("answer", END)
    graph.add_edge("extract", END)
    graph.add_edge("not_found", END)
    return graph.compile()


AGENT = build_graph()


def run_agent(question: str) -> dict:
    final = AGENT.invoke({"question": question})
    return {
        "answer": final["answer"],
        "tool": final["tool"],
        "sources": final.get("relevant", []),
        "requirements": final.get("requirements", []),
        "trace": final["trace"],
    }


def main():
    question = " ".join(sys.argv[1:]) or input("Request: ")
    result = run_agent(question)
    for step in result["trace"]:
        print("  >", step)
    print()
    print(result["answer"])
    for req in result["requirements"]:
        print(f"{req['id']} [{req['type']}, {req['strength']}] {req['text'][:100]}")
    for number, chunk in enumerate(result["sources"], start=1):
        print(f"[{number}] {chunk['doc']} | {chunk['section']} | page {chunk['page']}")


if __name__ == "__main__":
    main()
