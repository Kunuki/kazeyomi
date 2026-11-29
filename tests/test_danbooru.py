from kazeyomi.sources import danbooru


def test_tag_profile_filters_meta_and_threshold():
    posts = [{"tag_string_general": "black_hair solo short_hair highres"}] * 9 + [{"tag_string_general": "black_hair hat"}]
    prof = danbooru.tag_profile(posts)
    assert prof["black_hair"] == 1.0
    assert prof["short_hair"] == 0.9
    assert prof["hat"] == 0.1  # 10% >= 8% threshold, kept
    assert "solo" not in prof and "highres" not in prof
    rare = [{"tag_string_general": "black_hair"}] * 19 + [{"tag_string_general": "scarf"}]
    assert "scarf" not in danbooru.tag_profile(rare)  # 5% < 8%


def test_romaji_candidates_orders():
    c = danbooru._romaji_candidates("Satoru Gojou", ["Satoru Gojo"])
    assert "satoru_gojo" in c and "gojo_satoru" in c
