# SafetyDocs RAG

A small, fully local **Retrieval-Augmented Generation** system over public technical / functional-safety
documents, with **requirements extraction** and a small **agentic RAG** loop in LangGraph.

![Web UI: an answer with clickable citations and its source chunks](docs/web-ui.jpg)

Documents used (public). They are not in the repository: download them and save them in `data/`
under exactly these file names, because `ingest.py` reads them by name.

| Save as `data/…` | Document | Official source |
|---|---|---|
| `fda_software_validation.pdf` | FDA — General Principles of Software Validation | [fda.gov (direct PDF)](https://www.fda.gov/media/73141/download) |
| `eu_machinery_2023_1230.pdf` | EU Machinery Regulation 2023/1230 | [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2023/1230/oj) → download the English PDF |
| `nasa_std_8739_8b.pdf` | NASA-STD-8739.8B Software Assurance and Software Safety | [NASA Technical Standards System](https://standards.nasa.gov/standard/NASA/NASA-STD-87398) → Revision B PDF |

Everything runs locally: **Ollama** (`llama3.2` for generation, `nomic-embed-text` for embeddings),
**Postgres + pgvector**, **FastAPI**. No data leaves the machine, which matches how safety companies
self-host models (e.g. vLLM on Kubernetes/OpenShift).

## Architecture

```
            OFFLINE (ingest.py)                                ONLINE (app.py)
 PDF ─► text per page ─► drop headers/footers          question
     ─► split by section headings                         │
     ─► 250-word chunks, 50-word overlap             ┌────┴─────┐
     ─► embed (nomic-embed-text)                  vector     keyword (Postgres FTS)
     ─► Postgres: text + metadata + vector(768)      └────┬─────┘
        + generated tsvector column                  Reciprocal Rank Fusion
                                                          │
                                         top-k chunks ─► prompt with numbered sources
                                                          │
                                         llama3.2 ─► answer with [1], [2] citations
                                                     or "Not found in the documents."
```

Agent (`agent.py`, LangGraph):

```
route ─► retrieve ─► grade ──relevant──► answer | extract ─► END
            ▲           │
            └─rewrite───┘ (not relevant, attempts < 3)
                        │
                        └─ attempts = 3 ─► not_found ─► END
```

## Files

| File | What it does |
|---|---|
| `ingest.py` | PDF → cleaned text → sections → overlapping chunks → embeddings → Postgres |
| `schema.sql` | `chunks` table, `vector(768)` column + HNSW index, generated `tsvector` + GIN index |
| `llm.py` | Ollama wrappers: `embed_many`, `generate`, `generate_json` (structured output) |
| `search.py` | vector search, keyword search, hybrid search with RRF |
| `ask.py` | grounded prompt + answer with citations |
| `extract.py` | requirements extraction (regex finds verbatim shall/must/should, LLM classifies) |
| `agent.py` | LangGraph agent: route → retrieve → self-check → re-query (max 3) → answer/extract/not found |
| `evaluate.py` + `eval_set.json` | 19 question → expected source pairs; recall@k and MRR per search mode |
| `app.py` | FastAPI: `/health`, `/search`, `/ask`, `/requirements`, `/agent`; serves the UI at `/` |
| `static/index.html` | web UI: plain HTML + vanilla JS, a thin client over the API (no build step) |
| `tests/` | pytest unit tests (no database or LLM needed: external calls are mocked) |
| `rag_v1.py` | the first, framework-free RAG over toy data (learning step) |

## Run it

Prerequisites: Docker, [Ollama](https://ollama.com) running on the host.

```bash
ollama pull llama3.2
ollama pull nomic-embed-text

docker compose up -d --build                       # Postgres + API
docker compose run --rm api python ingest.py       # load the PDFs from data/
```

Open http://localhost:8000 for the web UI (Ask / Requirements / Agent tabs), or
http://localhost:8000/docs for the Swagger UI.

Without Docker for the API (local development):

```bash
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt
docker compose up -d db
python ingest.py
uvicorn app:app --reload
```

### Examples

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "When is software classified as safety-critical?"}'

curl -X POST localhost:8000/requirements -H "Content-Type: application/json" \
     -d '{"section": "1.2.6.", "doc": "EU"}'

curl -X POST localhost:8000/agent -H "Content-Type: application/json" \
     -d '{"question": "Extract the requirements about power supply failure of machinery"}'
```

Command line: `python ask.py "..."`, `python extract.py "Article 10"`, `python agent.py "..."`.

## Tests and evaluation

```bash
pytest                 # 38 unit tests, ~1 s, no services needed
python evaluate.py     # needs the database and Ollama
```

Retrieval results on the 19-question eval set:

| mode | recall@1 | recall@3 | recall@5 | MRR@5 |
|---|---|---|---|---|
| vector  | 1.00 | 1.00 | 1.00 | 1.00 |
| keyword | 0.37 | 0.63 | 0.63 | 0.46 |
| hybrid  | 0.68 | 0.79 | 0.89 | 0.75 |

Honest reading of these numbers:
- The eval set is small and I wrote it myself; the questions are paraphrases close to section titles, and
  section titles are part of the embedded text, so this set favours vector search.
- Keyword search uses an OR query over stemmed words. In these documents words like *software*,
  *validation*, *shall* appear everywhere, so OR matches are noisy, and RRF lets that noise push good
  vector hits down. Weighting the keyword list lower did not change results here.
- Next steps: AND-first keyword query with OR fallback, a cross-encoder reranker after fusion,
  and a larger eval set including exact-identifier questions (e.g. "SWE-146", "21 CFR 820.70(i)").

## Design choices (short)

- **Chunking by section, then 250 words with 50 overlap**: chunks never mix two sections, so citations stay
  correct; overlap keeps sentences that cross a window border.
- **Title + section prepended to the embedded text** (not the stored text): a chunk saying "the manufacturer
  shall…" still carries which regulation it is from.
- **pgvector instead of a separate vector DB**: one database for text, metadata, vectors and full-text search;
  transactions, backups and SQL joins for free. Good enough to millions of vectors with HNSW.
- **RRF** merges ranks, not scores, because cosine distance and `ts_rank` are on different scales.
- **Temperature 0** and "answer only from the sources, else say not found": fewer hallucinations, reproducible.
- **Citation check**: an answer must cite at least one source, and only numbers that exist (`[7]` with 5
  sources is rejected). If not, one retry with a stronger instruction (a changed prompt, since temperature 0
  repeats itself), then the answer is rejected rather than shown without traceable sources. Used by `/ask`
  and the agent.
- **Requirements text is copied verbatim** by a rule; the LLM only classifies. In safety work the exact
  wording matters and must be traceable to document/section/page.
- **Structured output** (`format` = JSON schema in Ollama) + validation + fallbacks, because a 3B model's
  JSON is not always right.

## Known limitations

- Small local model (llama3.2 3B): classification and relevance grading are sometimes wrong.
- Some running headers/footers still leak into chunks when the PDF joins them with body text.
- List items like "(a) … shall not start unexpectedly" are extracted without their lead-in sentence.
- No authentication, rate limiting or streaming — this is a learning / demo project.
