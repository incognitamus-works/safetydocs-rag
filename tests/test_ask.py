from ask import NOT_FOUND, build_prompt
from conftest import make_chunk


def test_prompt_numbers_sources_and_includes_metadata():
    chunks = [make_chunk(1, doc="FDA", section="4.9", page=17, text="Independence of review.")]
    prompt = build_prompt("Who reviews?", chunks)
    assert "[1] FDA, section 4.9, page 17" in prompt
    assert "Independence of review." in prompt
    assert prompt.endswith("Question: Who reviews?")


def test_prompt_tells_model_how_to_refuse():
    assert NOT_FOUND in build_prompt("q", [])
