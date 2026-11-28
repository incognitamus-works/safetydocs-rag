"""Thin wrappers around the Ollama HTTP API: embeddings and text generation."""
import json
import os

import requests

# Configurable so the same code runs on the host (localhost) and inside Docker (host.docker.internal).
OLLAMA = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")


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


def generate_json(prompt: str, schema: dict, max_tokens: int = 1024) -> dict:
    """Structured output: Ollama constrains the model's tokens so the reply is valid JSON matching `schema`.

    This is much more reliable than asking "please answer in JSON" and hoping: a small model like
    llama3.2 (3B) often adds prose or breaks the format. We still parse and the caller still checks
    the values, because "valid JSON" does not mean "correct content".

    max_tokens caps the reply length: with arrays in the schema a small model sometimes keeps adding
    items forever. A cut-off reply is invalid JSON -> json.loads raises ValueError -> caller falls back.
    """
    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "num_predict": max_tokens},
    }
    response = requests.post(f"{OLLAMA}/api/generate", json=payload, timeout=300)
    response.raise_for_status()
    return json.loads(response.json()["response"])
