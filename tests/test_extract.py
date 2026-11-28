import extract
from conftest import make_chunk


def test_strength():
    assert extract.strength_of("The manufacturer shall ensure safety.") == "mandatory"
    assert extract.strength_of("Users MUST log in.") == "mandatory"
    assert extract.strength_of("Testing should start early.") == "recommended"


def test_find_candidates_keeps_only_modal_sentences_verbatim():
    text = "This section describes guards. Fixed guards shall be held in place by fasteners. They are nice."
    candidates = extract.find_candidates([make_chunk(1, doc="EU", section="1.4.2.1", page=54, text=text)])
    assert [c["text"] for c in candidates] == ["Fixed guards shall be held in place by fasteners."]
    assert candidates[0]["source"] == {"doc": "EU", "section": "1.4.2.1", "page": 54}


def test_find_candidates_skips_cut_sentences_and_duplicates():
    first = "The system shall stop safely. The operator shall be warned when the"   # last sentence cut off
    second = "warned when the guard opens. The system shall stop safely."           # first sentence cut off
    candidates = extract.find_candidates([make_chunk(1, text=first), make_chunk(2, text=second)])
    assert [c["text"] for c in candidates] == ["The system shall stop safely."]


def test_classify_ignores_invalid_llm_items(monkeypatch):
    def fake(prompt, schema, max_tokens):
        return {"items": [{"index": 0, "type": "safety"},
                          {"index": 7, "type": "safety"},     # index out of range
                          {"index": 1, "type": "banana"}]}    # type not allowed
    monkeypatch.setattr(extract, "generate_json", fake)
    assert extract.classify(["a", "b"]) == ["safety", "other"]


def test_classify_survives_invalid_json(monkeypatch):
    def broken(prompt, schema, max_tokens):
        raise ValueError("not JSON")
    monkeypatch.setattr(extract, "generate_json", broken)
    assert extract.classify(["a"]) == ["other"]


def test_extract_requirements_assigns_ids(monkeypatch):
    monkeypatch.setattr(extract, "classify", lambda sentences: ["safety"] * len(sentences))
    reqs = extract.extract_requirements([make_chunk(1, text="Guards shall be fixed. Doors must be locked.")])
    assert [r["id"] for r in reqs] == ["REQ-001", "REQ-002"]
    assert all(r["type"] == "safety" for r in reqs)
