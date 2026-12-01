import ask
from ask import CITATION_REMINDER, NOT_FOUND, UNCITED, build_prompt, generate_cited, has_valid_citations
from conftest import make_chunk


def test_prompt_numbers_sources_and_includes_metadata():
    chunks = [make_chunk(1, doc="FDA", section="4.9", page=17, text="Independence of review.")]
    prompt = build_prompt("Who reviews?", chunks)
    assert "[1] FDA, section 4.9, page 17" in prompt
    assert "Independence of review." in prompt
    assert prompt.endswith("Question: Who reviews?")


def test_prompt_tells_model_how_to_refuse():
    assert NOT_FOUND in build_prompt("q", [])


def test_has_valid_citations():
    assert has_valid_citations("Reviews are independent [1].", 3)
    assert has_valid_citations("See [1] and [3].", 3)
    assert not has_valid_citations("Reviews are independent.", 3)      # no citation at all
    assert not has_valid_citations("See [1] and [7].", 3)              # [7] does not exist
    assert not has_valid_citations("See [0].", 3)                      # numbering starts at 1


def fake_generate(replies):
    """Returns the replies in order and records every prompt it was given."""
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return replies[len(prompts) - 1]
    return generate, prompts


def test_cited_answer_is_accepted_first_time(monkeypatch):
    generate, prompts = fake_generate(["Answer [1]."])
    monkeypatch.setattr(ask, "generate", generate)
    assert generate_cited("q", [make_chunk(1)]) == "Answer [1]."
    assert len(prompts) == 1                                          # no retry needed


def test_uncited_answer_is_retried_with_a_stronger_prompt(monkeypatch):
    generate, prompts = fake_generate(["Answer without citation.", "Answer [1]."])
    monkeypatch.setattr(ask, "generate", generate)
    assert generate_cited("q", [make_chunk(1)]) == "Answer [1]."
    assert prompts[1] == prompts[0] + CITATION_REMINDER               # retry prompt is different


def test_answer_rejected_after_retry(monkeypatch):
    generate, prompts = fake_generate(["No citation.", "Still none, and a fake one [9]."])
    monkeypatch.setattr(ask, "generate", generate)
    assert generate_cited("q", [make_chunk(1)]) == UNCITED
    assert len(prompts) == 2                                          # exactly one retry


def test_not_found_is_accepted_without_citations(monkeypatch):
    generate, prompts = fake_generate([' "Not found in the documents." '])
    monkeypatch.setattr(ask, "generate", generate)
    assert generate_cited("q", [make_chunk(1)]) == NOT_FOUND
    assert len(prompts) == 1
