import requests

import agent
import ask
from conftest import make_chunk


def test_after_grade_routing():
    assert agent.after_grade({"relevant": [1], "tool": "search_documents", "attempts": 1}) == "answer"
    assert agent.after_grade({"relevant": [1], "tool": "extract_requirements", "attempts": 1}) == "extract"
    assert agent.after_grade({"relevant": [], "tool": "search_documents", "attempts": 1}) == "retrieve"
    assert agent.after_grade({"relevant": [], "tool": "search_documents", "attempts": 3}) == "not_found"


def fake_llm(relevant_by_attempt):
    """Fake generate_json: the router picks search; the grader answers from `relevant_by_attempt`."""
    calls = {"grade": 0}

    def generate_json(prompt, schema, max_tokens=1024):
        if "tool" in schema["properties"]:
            return {"tool": "search_documents", "query": "first query"}
        result = {"relevant": relevant_by_attempt[calls["grade"]], "better_query": f"retry {calls['grade']}"}
        calls["grade"] += 1
        return result
    return generate_json


def setup_fakes(monkeypatch, fake_connect, relevant_by_attempt):
    queries = []

    def fake_search(conn, query, k, mode):
        queries.append(query)
        return [make_chunk(1, text="chunk text")]
    monkeypatch.setattr(agent.psycopg, "connect", fake_connect)
    monkeypatch.setattr(agent, "search", fake_search)
    monkeypatch.setattr(agent, "generate_json", fake_llm(relevant_by_attempt))
    monkeypatch.setattr(ask, "generate", lambda prompt: "The answer [1].")   # used by generate_cited
    return queries


def test_agent_gives_up_after_max_attempts(monkeypatch, fake_connect):
    queries = setup_fakes(monkeypatch, fake_connect, [[], [], []])
    result = agent.run_agent("unanswerable question")
    assert result["answer"] == agent.NOT_FOUND
    assert queries == ["first query", "retry 0", "retry 1"]      # re-queried with the rewritten query
    assert result["sources"] == []


def test_agent_retries_then_answers(monkeypatch, fake_connect):
    queries = setup_fakes(monkeypatch, fake_connect, [[], [0]])
    result = agent.run_agent("question")
    assert result["answer"] == "The answer [1]."
    assert len(queries) == 2
    assert len(result["sources"]) == 1


def test_route_and_grade_survive_ollama_errors(monkeypatch):
    def down(prompt, schema, max_tokens=1024):
        raise requests.ConnectionError("Ollama is not running")
    monkeypatch.setattr(agent, "generate_json", down)

    routed = agent.route({"question": "my question"})
    assert routed["tool"] == "search_documents"       # safe default
    assert routed["query"] == "my question"           # falls back to the original question

    chunks = [make_chunk(1), make_chunk(2)]
    graded = agent.grade({"question": "q", "query": "q", "chunks": chunks, "trace": []})
    assert graded["relevant"] == chunks               # fail open: keep all chunks


def test_agent_rejects_answer_without_citations(monkeypatch, fake_connect):
    setup_fakes(monkeypatch, fake_connect, [[0]])
    monkeypatch.setattr(ask, "generate", lambda prompt: "An answer with no citations.")
    result = agent.run_agent("question")
    assert result["answer"] == ask.UNCITED
    assert result["trace"][-1] == "answer: rejected, no valid citations after retry"
