"""The results export (kazeyomi export) and the review UI (kazeyomi review): export from a tiny pipeline run, serve, mark."""
from __future__ import annotations

import json
import sqlite3
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from kazeyomi import config, db, results, ui

TYPES = results.DERE_ORDER


def _pipeline_db(path):
    con = sqlite3.connect(path)
    con.executescript("""CREATE TABLE experiment(name TEXT PRIMARY KEY, kind TEXT NOT NULL, params_json TEXT NOT NULL, meta_json TEXT NOT NULL, updated_at TEXT NOT NULL);
                         CREATE TABLE result(experiment TEXT NOT NULL, character_id INTEGER NOT NULL, payload_json TEXT NOT NULL, PRIMARY KEY(experiment, character_id));""")
    meta = {"dere_types": {"tsundere": {"description": "cold outside, warm inside", "groups": [["warmth-"], ["warmth+"]]}}, "facet_names": list(results.POLES)}
    for name in results.RUNS:
        con.execute("INSERT INTO experiment VALUES (?, 'x', '{}', ?, '2026-11-27T10:00:00')", (name, json.dumps(meta if name == "review" else {})))
    poles = {f: [0, 0] for f in results.POLES}
    poles["warmth"] = [0.9, 0.8]; poles["pride"] = [0.75, 0]
    rows = {
        "review": {408: {"dere": {"tsundere": 0.7, "genki": 0.2}, "dere_pct": {"tsundere": 0.9}, "facet_poles": poles, "result": {"verdict": "two-way"}, "nearest": [409]},
                   409: {"dere": {}, "facet_poles": {f: [0, 0] for f in results.POLES}, "verdict": "flat", "nearest": [408]}},
        "evidence_profile": {408: {"extra": {"facets": {"warmth": {"coverage": 2, "driver": "text_anilist", "items": [
            {"pole": "high", "source": "text_anilist", "s": 0.9, "text": "kind to her friends"}, {"pole": "low", "source": "text_mal", "s": 0.8, "text": "cold to strangers"},
            {"pole": "high", "source": "text_mal", "s": 0.5, "text": "kind to her friends"}]}}}}},
        "age_profile": {408: {"extra": {"age": 17.0, "stage": "high school"}}},
        "loli_profile_v3": {408: {"extra": {"presented": "female", "recorded_gender": "female", "crossing": False}},
                            409: {"extra": {"presented": "male", "recorded_gender": "female", "crossing": True}}},
        "loli_design_Fpriorfan": {
            408: {"extra": {"state": "loli-like", "p_verdict": 0.93, "presented": "female", "evidence": [
                "design Fpriorfan: score 93%, p 93%, 7 pictures", "fan tags: 30 of 300 posts loli / oppai_loli / shota (10.0%)", "height 140 cm (context, not an input)"]}},
            409: {"extra": {"state": "not loli-like", "p_verdict": 0.04, "presented": "male", "evidence": []}}},
    }
    for name, per in rows.items():
        con.executemany("INSERT INTO result VALUES (?, ?, ?)", [(name, c, json.dumps(p)) for c, p in per.items()])
    con.commit(); con.close()


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "db" / "anime.sqlite")
    monkeypatch.setattr(config, "IMAGES_DIR", tmp_path / "data" / "images")
    monkeypatch.setattr(config, "RESULTS_DB", tmp_path / "results" / "kazeyomi.sqlite")
    monkeypatch.setattr(config, "MARKS_PATH", tmp_path / "results" / "review_marks.json")
    conn = db.connect(config.DB_PATH)
    conn.execute("INSERT INTO anime(anime_id, title, year, type, popularity) VALUES (1, 'Lucky Star', 2007, 'TV', 500)")
    conn.execute("INSERT INTO character(character_id, canonical_name, native_name, gender, rank, image_url) VALUES (408, 'Konata Izumi', '泉こなた', 'Female', 1, 'https://img/408.png')")
    conn.execute("INSERT INTO character(character_id, canonical_name, rank) VALUES (409, 'Sojiro Izumi', 2)")
    conn.execute("INSERT INTO character_anime VALUES (408, 1, 'MAIN', 'anilist')")
    conn.execute("INSERT INTO character_anime VALUES (409, 1, 'SUPPORTING', 'anilist')")
    conn.execute("INSERT INTO character_text VALUES (408, 'anilist', 'bio', 'An otaku girl.')")
    (tmp_path / "data" / "images" / "408").mkdir(parents=True)
    (tmp_path / "data" / "images" / "408" / "a.jpg").write_bytes(b"\xff\xd8jpeg")
    conn.execute("INSERT INTO image(image_id, character_id, source, source_url, local_path, score, kind) VALUES (1, 408, 'anilist', 'u1', 'data/images/408/a.jpg', 1, 'official_art')")
    conn.execute("INSERT INTO image(image_id, character_id, source, source_url, local_path, score, kind) VALUES (2, 408, 'mal', 'u2', '../../etc/passwd', 0, 'official_art')")
    conn.commit()
    (tmp_path / "pipeline").mkdir()
    (tmp_path / "pipeline" / "focus_shows.json").write_text(json.dumps({"shows": [{"name": "Lucky Star", "patterns": ["%lucky%star%"]}]}))
    (tmp_path / "results").mkdir()
    config.MARKS_PATH.write_text(json.dumps({"408": {"loli": {"v": "ok", "at": "2026-11-28T18:00:00", "state": "loli-like"}, "note": "right"}}))
    _pipeline_db(tmp_path / "exp.sqlite")
    results.export(config.RESULTS_DB, pipeline_db=tmp_path / "exp.sqlite", main_db=config.DB_PATH)
    ui._local.__dict__.clear(); ui._cache.clear()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    ui._local.__dict__.clear(); ui._cache.clear()


def _get(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.headers.get_content_type(), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get_content_type(), e.read()


def _post(url, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_export_tables(server):
    con = sqlite3.connect(config.RESULTS_DB)
    assert con.execute("SELECT name, age_years, school_stage, thumb_image_id FROM character WHERE character_id=408").fetchone() == ("Konata Izumi", 17.0, "high school", 1)
    assert con.execute("SELECT top_type, shape, n_pronounced FROM personality WHERE character_id=408").fetchone() == ("tsundere", "dual", 3)
    assert con.execute("SELECT shape FROM personality WHERE character_id=409").fetchone() == ("quiet",)
    assert con.execute("SELECT count(*) FROM facet_score WHERE character_id=409").fetchone() == (0,)  # facets without evidence are left out
    assert con.execute("SELECT pole, text FROM evidence WHERE character_id=408 ORDER BY pole, ord").fetchall() == [("high", "kind to her friends"), ("low", "cold to strangers")]
    assert con.execute("SELECT call, p, pictures, fan_posts, fan_tagged, fan_share FROM loli_design WHERE character_id=408").fetchone() == ("loli", 0.93, 7, 300, 30, 0.1)
    assert con.execute("SELECT recorded_gender, crossing FROM loli_design WHERE character_id=409").fetchone() == ("female", 1)
    assert con.execute("SELECT text, context FROM loli_evidence WHERE character_id=408 ORDER BY ord").fetchall()[2] == ("height 140 cm", 1)
    assert con.execute("SELECT s.name, count(*) FROM show s JOIN show_character USING(show_id)").fetchone() == ("Lucky Star", 2)
    assert con.execute("SELECT aspect, verdict FROM reviewer_mark").fetchall() == [("loli", "ok")]
    assert json.loads(con.execute("SELECT value FROM meta WHERE key='counts'").fetchone()[0])["characters"] == 2


def test_pages_and_api(server):
    status, ctype, body = _get(server + "/")
    assert status == 200 and ctype == "text/html" and b"KazeYomi" in body and b'data-v="review"' in body
    r = json.loads(_get(server + "/api/roster")[2])
    row = dict(zip(r["fields"], r["rows"][0]))
    assert row["name"] == "Konata Izumi" and r["states"][row["ld"]] == "loli-like" and row["fan"] == 10.0 and row["worlds"] == [0] and row["main"] == 1
    assert row["poles"][0] == ["warmth", 1, 0.9] and r["dere_types"][row["top"]] == "tsundere"
    c = json.loads(_get(server + "/api/card/408")[2])
    assert c["design"]["state"] == "loli-like" and c["bio"] == "An otaku girl." and c["kin"][0]["id"] == 409 and c["anime"][0]["main"]
    assert next(f for f in c["facets"] if f["facet"] == "warmth")["evidence"]["low"][0]["text"] == "cold to strangers"
    assert _get(server + "/api/card/999")[0] == 404
    assert json.loads(_get(server + "/api/types")[2])["types"][0]["n_top"] == 1


def test_images_stay_inside_data(server):
    status, ctype, body = _get(server + "/img/1")
    assert status == 200 and ctype == "image/jpeg" and body == b"\xff\xd8jpeg"
    req = urllib.request.Request(server + "/img/2")
    opener = urllib.request.build_opener(type("NoRedirect", (urllib.request.HTTPRedirectHandler,), {"redirect_request": lambda *a, **k: None}))
    with pytest.raises(urllib.error.HTTPError) as e:
        opener.open(req)
    assert e.value.code == 302 and e.value.headers["Location"] == "https://img/408.png"  # a path outside data/images falls back to the portrait


def test_marks(server):
    assert _post(server + "/api/mark", {"character_id": 408, "aspect": "personality", "value": "wrong"})[1]["mark"]["personality"]["top"] == "tsundere"
    assert _post(server + "/api/mark", {"character_id": 409, "aspect": "loli", "value": "ok"})[1]["mark"]["loli"]["state"] == "not loli-like"
    assert _post(server + "/api/mark", {"character_id": 408, "aspect": "mood", "value": "ok"})[0] == 400
    assert _post(server + "/api/mark", {"character_id": 408, "aspect": "loli", "value": "maybe"})[0] == 400
    m = json.loads(_get(server + "/api/marks")[2])
    assert m["408"]["note"] == "right" and m["408"]["loli"]["v"] == "ok" and m["409"]["loli"]["v"] == "ok"
    _post(server + "/api/mark", {"character_id": 409, "aspect": "loli", "value": None})
    assert "409" not in json.loads(_get(server + "/api/marks")[2])  # an entry with nothing left is removed


def test_guest_rule():
    """A character listed under a show is a guest when fewer of its credited anime belong to the show's world than not;
    the world includes other-titled anime that >= 2 other cast members share (spin-offs, sequels, crossovers)."""
    titles = {1: ("lucky☆star", ""), 2: ("lucky☆star ova", ""), 3: ("miyakawa-ke no kuufuku", ""), 4: ("suzumiya haruhi", ""),
              5: ("haruhi 2", ""), 6: ("haruhi 3", ""), 7: ("kannagi", ""), 8: ("other show", ""),
              30: ("youjo senki", "saga of tanya the evil"), 31: ("isekai quartet", ""), 32: ("isekai quartet 2", ""), 33: ("isekai quartet 3", "")}
    credits = {"konata": {1, 2, 3, 7}, "hikage": {1, 3}, "hinata": {1, 3}, "haruhi": {1, 4, 5, 6}, "tie": {1, 8},
               "narrator": {1} | set(range(100, 120)),
               "tanya": {30, 31, 32, 33}, "visha": {30, 31, 32, 33}, "weiss": {30, 31, 32}}
    titles.update({a: (f"unrelated {a}", "") for a in range(100, 120)})
    ls = ui.guests_of(["%lucky%star%"], titles, credits, ["konata", "hikage", "hinata", "haruhi", "tie", "narrator"])
    assert ls == {"haruhi", "narrator"}  # the spin-off counts for Konata / Hikage / Hinata (others share it); a 1:1 tie stays
    ys = ui.guests_of(["%youjo senki%"], titles, credits, ["tanya", "visha", "weiss"])
    assert ys == set()  # a crossover of the cast (Isekai Quartet) does not turn the cast into guests of their own show
    assert ui.guests_of(["%youjo senki%"], titles, credits, ["tanya"], min_shared=2) == {"tanya"}  # alone, the crossover is outside
    assert ui._like("%lucky%star%", "lucky☆star ova") and not ui._like("naruto%", "boruto: naruto next generations")


def test_roster_without_guests(server):
    r = json.loads(_get(server + "/api/roster")[2])
    assert ui.show_guests() == {0: set()}  # the fixture's only show has no guests
    assert r["worlds"][0]["n"] == sum(1 for row in r["rows"] if 0 in row[r["fields"].index("worlds")])
