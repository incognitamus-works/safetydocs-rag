"""Thin wrappers around the Ollama HTTP API: embeddings and text generation."""
import requests

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"


def embed_many(texts: list[str]) -> list[list[float]]:
    """Embed several texts in one HTTP call (much faster than one call per text)."""
    response = requests.post(
        f"{OLLAMA}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["embeddings"]


def embed(text: str) -> list[float]:
    return embed_many([text])[0]


def generate(prompt: str) -> str:
    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }
    response = requests.post(f"{OLLAMA}/api/generate", json=payload, timeout=300)
    response.raise_for_status()
    return response.json()["response"]
