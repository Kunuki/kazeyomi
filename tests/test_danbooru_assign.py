from kazeyomi.sources.danbooru_assign import decide, score_candidates, tag_base, title_match


def test_tag_base_strips_qualifier_and_sorts_tokens():
    assert tag_base("monkey_d._luffy") == "d luffy monkey"
    assert tag_base("nami_(one_piece)") == "nami"


def test_alias_cannot_outrank_the_real_name():
    cands = [("joker_(persona_5)", 1441, 0.0), ("donquixote_doflamingo", 400, 0.02)]
    scored = score_candidates("Doflamingo Donquixote", ["Joker", "Doffy"], cands, ("one_piece",))
    decision, best, _ = decide(scored)
    assert decision == "assign" and best["tag"] == "donquixote_doflamingo"


def test_same_given_name_in_one_series_is_separated():
    cands = [("erza_scarlet", 1241, 0.2), ("erza_knightwalker", 90, 0.01)]
    decision, best, second = decide(score_candidates("Erza Scarlet", ["Erza", "Titania"], cands))
    assert decision == "assign" and best["tag"] == "erza_scarlet" and second < 60


def test_one_bad_token_blocks_assignment():
    cands = [("hiiragi_shinoa", 900, 0.3)]
    decision, best, _ = decide(score_candidates("Shinya Hiiragi", [], cands))
    assert decision != "assign"


def test_crossover_guest_fails_the_overlap_test():
    # commander_(nikke) shows up in NieR posts as a guest: perfect name match, near-zero overlap
    cands = [("commander_(nikke)", 5000, 0.01, 0.02)]
    decision, _, _ = decide(score_candidates("Shirei-kan", ["Commander"], cands))
    assert decision == "review"
    cands = [("yorha_commander", 5000, 0.01, 0.9)]  # full two-word alias with real overlap assigns
    assert decide(score_candidates("Shirei-kan", ["YoRHa Commander"], cands))[0] == "assign"


def test_weak_copyright_only_reaches_review():
    cands = [("finral_roulacase", 300, 0.1)]
    assert decide(score_candidates("Finral Roulacase", [], cands), strong_copyright=False)[0] == "review"


def test_title_match_handles_franchise_and_rejects_cousins():
    assert title_match("one_piece", ["One Piece Film: Red"])
    assert not title_match("fate/grand_order", ["Fate/Zero"])


def test_tokens_match_one_to_one_and_relatives_are_separated():
    # Joshua Juukulius is Julius Juukulius' brother: the surname must not pull the given name along
    cands = [("julius_juukulius", 800, 0.2, 1.0)]
    assert decide(score_candidates("Joshua Euclius", ["Joshua Juukulius"], cands))[0] != "assign"
    # "Biwa no Chichi" (Biwa's father) is not Biwa
    assert decide(score_candidates("Biwa no Chichi", [], [("biwa_(heike_monogatari)", 300, 0.3, 1.0)]))[0] != "assign"


def test_title_and_partial_aliases_only_reach_review():
    assert decide(score_candidates("Ryuuma Shimotsuki", ["The King"], [("king_(one_piece)", 2000, 0.1, 1.0)]))[0] != "assign"
    assert decide(score_candidates("Louis Moriarty", ["Louis James Moriarty"], [("james_moriarty", 500, 0.2, 1.0)]))[0] != "assign"
    # a full two-word alias still assigns
    assert decide(score_candidates("Towa Amane", ["Arthur Pencilgon"], [("arthur_pencilgon_(shangri-la_frontier)", 300, 0.2, 1.0)]))[0] == "assign"


def test_siblings_with_near_identical_names_and_relatives_go_to_review():
    assert decide(score_candidates("Hakuyuu Ren", [], [("ren_hakuryuu", 148, 0.1, 1.0)]))[0] != "assign"
    assert decide(score_candidates("Karen no Mama Kujou", [], [("kujou_karen", 900, 0.3, 1.0)]))[0] != "assign"
    # romanization variants still match exactly
    assert decide(score_candidates("Takaki Tohno", [], [("toono_takaki", 100, 0.3, 1.0)]))[0] == "assign"


def test_qualifier_must_fit_the_characters_series():
    from kazeyomi.sources.danbooru_assign import qualifier_consistent

    assert not qualifier_consistent("midori_(my-otome)", ["meitantei_conan"])
    assert qualifier_consistent("hibiki_(kancolle)", ["kantai_collection"])
    assert qualifier_consistent("stocking_(psg)", ["panty_&_stocking_with_garterbelt"])
    assert qualifier_consistent("simon_(ttgl)", ["tengen_toppa_gurren_lagann"])
    assert not qualifier_consistent("commander_(nikke)", ["nier:automata", "nier_(series)"])
    assert decide(score_candidates("Midori Ozaki", [], [("midori_(my-otome)", 34, 0.0, 0.73)], ("meitantei_conan",)))[0] != "assign"
