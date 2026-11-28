from conftest import make_chunk
from search import reciprocal_rank_fusion


def test_rrf_chunk_in_both_lists_wins():
    a, b, c = make_chunk(1), make_chunk(2), make_chunk(3)
    fused = reciprocal_rank_fusion([[a, b], [c, b]], k=3)
    assert fused[0]["id"] == 2          # rank 2 + rank 2 beats a single rank 1


def test_rrf_respects_k_and_no_duplicates():
    chunks = [make_chunk(i) for i in range(10)]
    fused = reciprocal_rank_fusion([chunks, list(reversed(chunks))], k=4)
    assert len(fused) == 4
    assert len({c["id"] for c in fused}) == 4


def test_rrf_single_list_keeps_order():
    chunks = [make_chunk(i) for i in range(5)]
    assert [c["id"] for c in reciprocal_rank_fusion([chunks], k=5)] == [0, 1, 2, 3, 4]
