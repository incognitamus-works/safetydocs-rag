from conftest import make_chunk
from evaluate import first_hit_rank, is_match, score

CASE = {"doc": "FDA", "section": "4.9."}


def test_is_match_needs_doc_and_section():
    assert is_match(make_chunk(1, doc="FDA Guidance", section="4.9. INDEPENDENCE"), CASE)
    assert not is_match(make_chunk(1, doc="EU Regulation", section="4.9. INDEPENDENCE"), CASE)
    assert not is_match(make_chunk(1, doc="FDA Guidance", section="4.1. REQUIREMENTS"), CASE)


def test_first_hit_rank():
    chunks = [make_chunk(1, doc="FDA", section="1."), make_chunk(2, doc="FDA", section="4.9. X")]
    assert first_hit_rank(chunks, CASE) == 2
    assert first_hit_rank(chunks[:1], CASE) is None


def test_score_recall_and_mrr():
    ranks = [1, 2, None, 4]
    assert score(ranks, 1) == {"recall": 0.25, "mrr": 0.25}
    assert score(ranks, 5)["recall"] == 0.75
    assert abs(score(ranks, 5)["mrr"] - (1 + 0.5 + 0.25) / 4) < 1e-9
