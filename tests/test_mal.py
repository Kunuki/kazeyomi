from pathlib import Path

from kazeyomi.sources import mal

FIX = Path(__file__).parent / "fixtures" / "mal"


def test_parse_cast():
    rows = mal.parse_cast((FIX / "cast.html").read_text(encoding="utf-8"))
    assert len(rows) >= 50
    first = rows[0]
    assert first["mal_char_id"] == 40881
    assert first["name"] == "Ackerman, Mikasa"
    assert first["role"] == "MAIN"
    assert first["favourites"] == 57380


def test_parse_character():
    rec = mal.parse_character((FIX / "char.html").read_text(encoding="utf-8"), 45627)
    assert rec is not None
    assert rec.name == "Levi"
    assert rec.native_name == "リヴァイ"
    assert rec.favourites == 147240
    bio = rec.texts["bio"]
    assert "humanity" in bio and "Levi Ackerman" in bio  # spoiler text kept
    assert "Show spoiler" not in bio and "ad-sas" not in bio
    roles = mal._parse_animeography_roles((FIX / "char.html").read_text(encoding="utf-8"))
    assert (16498, "SUPPORTING") in roles


def test_quoted_nicknames_become_aliases():
    html = (
        '<html><body><h1 class="title-name"><strong>Erza "Titania, Scarlet Knight" Scarlet</strong></h1>'
        '<h2 class="normal_header">Erza Scarlet <small>(エルザ・スカーレット)</small></h2>A knight.<br>'
        '<div class="normal_header">Voice Actors</div></body></html>'
    )
    rec = mal.parse_character(html, 1)
    assert rec.name == "Erza Scarlet"
    assert "Titania" in rec.aliases and "Scarlet Knight" in rec.aliases
    assert rec.native_name == "エルザ・スカーレット"
    assert rec.texts["bio"].startswith("A knight.")
