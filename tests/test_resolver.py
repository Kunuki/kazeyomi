from kazeyomi import db, store
from kazeyomi.models import CharacterRecord
from kazeyomi.resolve import resolver


def _anime(conn, aid, title):
    conn.execute("INSERT INTO anime(anime_id, title, anilist_id, mal_id) VALUES(?,?,?,?)", (aid, title, aid, aid))
    conn.commit()


def test_match_by_native_then_exact_then_fuzzy(tmp_db):
    _anime(tmp_db, 1, "Shingeki no Kyojin")
    _anime(tmp_db, 2, "Other show")
    levi = CharacterRecord(source="anilist", source_id="45627", name="Levi", native_name="リヴァイ",
                           aliases=["Levi Ackerman", "Captain Levi"], anime=[(1, "SUPPORTING")])
    mikasa = CharacterRecord(source="anilist", source_id="40881", name="Mikasa Ackerman", native_name="ミカサ・アッカーマン", anime=[(1, "MAIN")])
    levi_id = store.create_character(levi)
    store.create_character(mikasa)

    # native name match, MAL-style "Last, First"
    rec = CharacterRecord(source="mal", source_id="45627", name="Levi", native_name="リヴァイ", anime=[(1, None)])
    m = resolver.match(rec, [1])
    assert m and m.character_id == levi_id and m.method == "native"

    # exact token-key via alias, different order
    rec = CharacterRecord(source="mal", source_id="x", name="Ackerman, Levi", anime=[(1, None)])
    m = resolver.match(rec, [1])
    assert m and m.character_id == levi_id and m.method == "exact"

    # fuzzy: small spelling variation
    rec = CharacterRecord(source="mal", source_id="y", name="Mikasa Akerman", anime=[(1, None)])
    m = resolver.match(rec, [1])
    assert m and m.method == "fuzzy"

    # scoped to anime: same name in another anime must not match
    rec = CharacterRecord(source="mal", source_id="z", name="Levi", anime=[(2, None)])
    assert resolver.match(rec, [2]) is None


def test_attach_updates_favourites_and_rank(tmp_db):
    _anime(tmp_db, 1, "A")
    a = store.create_character(CharacterRecord(source="anilist", source_id="1", name="Alpha", favourites=10, anime=[(1, None)]))
    b = store.create_character(CharacterRecord(source="anilist", source_id="2", name="Beta", favourites=5, anime=[(1, None)]))
    store.attach(CharacterRecord(source="mal", source_id="9", name="Beta", favourites=500, texts={"bio": "x"}), b, match_method="exact")
    store.recompute_ranks()
    assert db.scalar("SELECT rank FROM character WHERE character_id=?", (b,)) == 1
    assert db.scalar("SELECT rank FROM character WHERE character_id=?", (a,)) == 2
    assert db.scalar("SELECT text FROM character_text WHERE character_id=? AND source='mal'", (b,)) == "x"
