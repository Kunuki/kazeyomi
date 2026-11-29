from kazeyomi.sources.anilist import clean_description


def test_clean_description_strips_markdown_and_spoilers():
    raw = "__Height:__ 160 cm<br>~!He is secretly [Levi Ackerman](https://x) !~\n\n\n\nLoyal."
    out = clean_description(raw)
    assert "__" not in out and "~!" not in out and "](" not in out
    assert "Levi Ackerman" in out and "Loyal." in out
    assert "\n\n\n" not in out
