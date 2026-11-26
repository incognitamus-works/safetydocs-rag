"""
RAG v1 — plain Python, no framework, no database.

Goal: understand every step of RAG before we add PDFs, Postgres, and FastAPI.
  1. Embed every chunk once (offline step, normally done at ingestion time).
  2. Embed the question.
  3. Rank chunks by cosine similarity, keep the top k.
  4. Put those chunks in a prompt and ask the LLM to answer WITH citations.
"""
import math

import requests

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"

# Toy data: short paraphrased snippets (NOT exact quotes from the real documents).
# Each chunk keeps metadata so we can cite it later: document, section, page.
CHUNKS = [
    {"doc": "NASA-STD-8739.8", "section": "4.2 Software Safety Criticality", "page": 14,
     "text": "Software is safety-critical if it can cause or contribute to a hazard, "
             "or if it is used to control or mitigate a hazard."},
    {"doc": "NASA-STD-8739.8", "section": "4.3 Hazard Analysis", "page": 16,
     "text": "The project shall perform a software hazard analysis and trace each "
             "software hazard control to a verification activity."},
    {"doc": "FDA General Principles of Software Validation", "section": "5.2.6 Testing", "page": 24,
     "text": "Software testing should include structural and functional tests. "
             "Test plans must define expected results before the tests are run."},
    {"doc": "FDA General Principles of Software Validation", "section": "6.1 Off-the-shelf Software", "page": 31,
     "text": "When a manufacturer uses off-the-shelf software, the manufacturer is still "
             "responsible for validating it for its intended use."},
    {"doc": "EU Machinery Regulation 2023/1230", "section": "Annex III 1.2.1 Control Systems", "page": 88,
     "text": "Control systems shall be designed so that a fault in the software or hardware "
             "of the control system does not lead to hazardous situations."},
    {"doc": "EU Machinery Regulation 2023/1230", "section": "Article 10 Obligations of Manufacturers", "page": 21,
     "text": "Manufacturers shall draw up technical documentation and keep it available "
             "for ten years after the machinery has been placed on the market."},
]


def embed(text: str) -> list[float]:
    """Turn text into a vector (list of 768 floats) using Ollama.

    TODO:
      - POST to f"{OLLAMA}/api/embed" with json={"model": EMBED_MODEL, "input": text}
      - the response JSON looks like {"embeddings": [[0.017, -0.005, ...]]}
        (a list of vectors, because you can send several inputs at once)
      - return the first (and only) vector
    """
    response = requests.post(
        f"{OLLAMA}/api/embed",
        json={"model": EMBED_MODEL, "input": text},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["embeddings"][0]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity: dot(a, b) / (length(a) * length(b)).

    1.0 = same direction (same meaning), 0 = unrelated.
    TODO: write it in plain Python (no numpy). Hints:
      - dot product: sum of a[i] * b[i]       -> zip(a, b) is your friend
      - length of a: square root of sum of a[i] * a[i]   -> math.sqrt
    """
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    return dot / (length_a * length_b)


def retrieve(question: str, chunks: list[dict], k: int = 3) -> list[tuple[float, dict]]:
    """Return the k chunks most similar to the question, best first, as (score, chunk).

    TODO:
      - embed the question (remember the "search_query: " prefix, see below)
      - compute cosine(question_vector, chunk["vector"]) for every chunk
      - sort by score, highest first, keep the first k
    """
    question_vector = embed("search_query: " + question)
    scored = [(cosine(question_vector, chunk["vector"]), chunk) for chunk in chunks]
    scored = sorted(scored, key=lambda pair: pair[0], reverse=True)
    return scored[:k]


def build_prompt(question: str, hits: list[tuple[float, dict]]) -> str:
    """Build the prompt: rules + numbered sources + the question.

    TODO: produce something like:

      Answer the question using ONLY the sources below.
      Cite sources like [1], [2]. If the answer is not in the sources,
      reply exactly: "Not found in the documents."

      [1] NASA-STD-8739.8, 4.3 Hazard Analysis, page 16
      The project shall perform ...

      [2] ...

      Question: <question>
    """
    lines = [
        "Answer the question using ONLY the sources below.",
        "The sources may use different words than the question; that is fine.",
        "Cite sources like [1], [2]. If the answer is not in the sources,",
        'reply exactly: "Not found in the documents."',
        "",
    ]
    for number, (score, chunk) in enumerate(hits, start=1):
        lines.append(f"[{number}] {chunk['doc']}, {chunk['section']}, page {chunk['page']}")
        lines.append(chunk["text"])
        lines.append("")
    lines.append(f"Question: {question}")
    return "\n".join(lines)


def generate(prompt: str) -> str:
    """Send the prompt to the LLM and return its answer.

    TODO: same as first_call.py, but use LLM_MODEL.
    Tip: add "options": {"temperature": 0} to the payload -> less creative, more repeatable.
    """
    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }
    response = requests.post(f"{OLLAMA}/api/generate", json=payload, timeout=300)
    response.raise_for_status()
    return response.json()["response"]


def main():
    # Offline step: embed every chunk once and store the vector on the chunk.
    # nomic-embed-text was trained with prefixes: "search_document: " for stored text,
    # "search_query: " for questions. Using them noticeably improves retrieval.
    print("Embedding chunks...")
    for chunk in CHUNKS:
        chunk["vector"] = embed("search_document: " + chunk["text"])

    while True:
        question = input("\nQuestion (empty to quit): ").strip()
        if not question:
            break
        hits = retrieve(question, CHUNKS, k=3)
        for score, chunk in hits:
            print(f"  {score:.3f}  {chunk['doc']} | {chunk['section']}")
        print("\n" + generate(build_prompt(question, hits)))


if __name__ == "__main__":
    main()
