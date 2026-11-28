"""Shared test helpers. All tests run WITHOUT Postgres or Ollama: external calls are replaced (mocked)."""
import contextlib

import pytest


def make_chunk(chunk_id: int, doc: str = "Doc", section: str = "1.1 Intro", page: int = 1, text: str = "text") -> dict:
    return {"id": chunk_id, "doc": doc, "section": section, "page": page, "text": text}


@pytest.fixture
def fake_connect():
    """A stand-in for psycopg.connect: usable in a `with` block, does nothing."""
    @contextlib.contextmanager
    def connect(*args, **kwargs):
        yield None
    return connect
