from ingest import MAX_WORDS, OVERLAP_WORDS, chunk_section, heading_of, remove_headers_footers, split_into_sections


def test_heading_numbered():
    assert heading_of("4.2 Software Safety Criticality") == ("4.2", "Software Safety Criticality")


def test_heading_fda_and_eu_styles():
    assert heading_of("SECTION 3.") == ("SECTION 3.", "")
    assert heading_of("Article 31") == ("Article 31", "")
    assert heading_of("ANNEX III") == ("ANNEX III", "")


def test_not_heading_table_of_contents():
    assert heading_of("3.1 Definitions ........ 5") is None


def test_not_heading_requirement_sentence():
    assert heading_of("4.2 The project shall perform a hazard analysis.") is None


def test_not_heading_reference():
    assert heading_of("Article 20(3) cannot be applied") is None


def test_remove_headers_footers_drops_repeated_lines():
    # Digits are ignored when comparing lines, so "Page 1 of 3" and "Page 2 of 3" count as the same line.
    bodies = ["alpha text", "beta text", "gamma text"]
    pages = [f"Official Journal\n{body}\nPage {i} of 3" for i, body in enumerate(bodies, start=1)]
    assert remove_headers_footers(pages) == bodies


def test_split_into_sections_keeps_page_numbers():
    pages = ["intro words here", "4.2 Safety Analysis\nthe analysis text"]
    sections = split_into_sections(pages)
    assert [s["section"] for s in sections] == ["Front matter", "4.2 Safety Analysis"]
    assert sections[1]["words"][0] == ("the", 2)


def test_chunk_section_overlap_and_pages():
    words = [(f"w{i}", 1 if i < 300 else 2) for i in range(500)]
    chunks = chunk_section({"section": "S", "words": words})
    step = MAX_WORDS - OVERLAP_WORDS
    assert len(chunks) == 3
    assert chunks[1]["text"].split()[0] == f"w{step}"                 # second chunk starts one step later
    assert chunks[0]["text"].split()[-OVERLAP_WORDS] == f"w{step}"    # ...and overlaps the first
    assert chunks[2]["page"] == 2                                     # page of the chunk's first word


def test_chunk_section_drops_tiny_sections():
    assert chunk_section({"section": "S", "words": [("a", 1)] * 5}) == []
