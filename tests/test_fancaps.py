"""fancaps mirror: show mapping, subset selection and shard arithmetic (no network)."""
from __future__ import annotations

import json

import polars as pl
import pytest

from kazeyomi import config, db
from kazeyomi.sources import fancaps


@pytest.fixture
def mirror(tmp_db, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "IMAGES_DIR", tmp_path / "images")
    monkeypatch.setattr(fancaps, "HF_DIR", tmp_path / "raw" / "fancaps" / "hf")
    monkeypatch.setattr(fancaps, "SHARED_DIR", tmp_path / "images" / "_shared" / "fancaps")
    tmp_db.executescript(
        """
        INSERT INTO anime(anime_id, title, title_english, mal_id, synonyms) VALUES (1, 'One Piece', 'ONE PIECE', 21, '[]'), (2, 'Cowboy Bebop', NULL, 1, '["カウボーイビバップ"]');
        INSERT INTO character(character_id, canonical_name, rank) VALUES (408, 'Luffy', 1), (3964, 'Spike', 2);
        CREATE TABLE danbooru_tag (character_id INTEGER PRIMARY KEY, tag TEXT, post_count INTEGER, method TEXT, status TEXT NOT NULL);
        INSERT INTO danbooru_tag VALUES (408, 'monkey_d._luffy', 1, 'native', 'found'), (3964, 'spike_spiegel', 1, 'romaji', 'found');
        """
    )
    tmp_db.commit()
    tdir = fancaps.HF_DIR / "x" / "tables"
    tdir.mkdir(parents=True)
    rows = []
    for i in range(1, 201):  # show 10 = One Piece via index, show 20 = 'Cowboy Bebop' via title, show 30 unmatched
        bid = 10 if i <= 120 else (20 if i <= 180 else 30)
        tags = ["solo", "monkey_d._luffy"] if i % 7 == 0 and bid == 10 else (["2boys", "spike_spiegel"] if i % 5 == 0 and bid == 20 else ["outdoors"])
        rows.append({"id": 1000 + i, "bangumi_id": bid, "bangumi_name": {10: "One Piece", 20: "Cowboy Bebop", 30: "Dragon Quest 1989"}[bid],
                     "episode_id": i // 40, "episode_name": f"ep{i // 40}", "width": 1920, "height": 1080, "file_size": 100_000,
                     "rating": "explicit" if i == 7 else "general", "has_face": True, "face_count": 1, "tags": tags})
    pl.DataFrame(rows).write_parquet(tdir / "table-1.parquet")
    # index: fancaps show 10 -> MAL 21
    (fancaps.HF_DIR / "idx").mkdir(parents=True)
    monkeypatch.setattr(fancaps, "_download", lambda repo, fn: _fake_download(tmp_path, repo, fn))
    return tmp_path


def _fake_download(tmp_path, repo, fn):
    if fn == "animes.parquet":
        p = tmp_path / "animes.parquet"
        pl.DataFrame({"id": [21], "fancaps_id": [10]}).write_parquet(p)
        return p
    if fn.startswith("images/") and fn.endswith(".json"):
        p = tmp_path / fn.replace("/", "_")
        p.write_text(json.dumps({"files": {"1040.jpg": {"offset": 0, "size": 3, "sha256": "x"}}}))
        return p
    raise AssertionError(fn)


def test_select_maps_shows_and_picks_character_and_sampled_frames(mirror):
    stats = fancaps.select(sample_every=40, max_per_character=0, solo_only=True)
    shows = {r["bangumi_id"]: (r["anime_id"], r["method"]) for r in db.all_rows("SELECT * FROM fancaps_anime")}
    assert shows == {10: (1, "index"), 20: (2, "title"), 30: (None, "none")}
    reasons = {r["id"]: r["reason"] for r in db.all_rows("SELECT id, reason FROM fancaps_image")}
    # ids 1040, 1080, 1120, 1160, 1200 are the 1-in-40 sample; luffy solo frames are i % 7 == 0 within show 10
    assert reasons[1080] == "sample" and reasons[1014] == "character" and 1007 not in reasons  # 1007 is explicit
    assert all(r == "sample" for i, r in reasons.items() if 1180 < i <= 1200)  # spike frames are not solo
    assert stats["characters"] == 1 and db.scalar("SELECT COUNT(*) FROM fancaps_image_character WHERE character_id=408") == stats["links"]
    # 2boys frames count once solo_only is off
    stats2 = fancaps.select(sample_every=0, solo_only=False)
    assert stats2["characters"] == 2
    assert db.scalar("SELECT COUNT(*) FROM fancaps_image WHERE reason='sample'") == 0  # pending rows no longer selected are dropped
    assert db.scalar("SELECT COUNT(*) FROM fancaps_image_character WHERE id NOT IN (SELECT id FROM fancaps_image)") == 0


def test_select_cap_per_character(mirror):
    fancaps.select(sample_every=0, max_per_character=3, solo_only=True)
    assert db.scalar("SELECT COUNT(*) FROM fancaps_image_character WHERE character_id=408") == 3


def test_record_links_downloaded_frames_to_character_images(mirror):
    from kazeyomi.sources import images

    images.ensure_schema()
    fancaps.select(sample_every=0, solo_only=True)
    fancaps._record([(1014, "done", "abc"), (1021, "failed", None), (1028, "missing", None)])
    assert db.scalar("SELECT status FROM fancaps_image WHERE id=1014") == "done"
    assert db.scalar("SELECT local_path FROM fancaps_image WHERE id=1014") == "images/_shared/fancaps/1014.jpg"
    assert db.scalar("SELECT status FROM fancaps_image WHERE id=1021") == "failed"
    row = db.one("SELECT character_id, kind, source, local_path FROM image WHERE source='fancaps'")
    assert (row["character_id"], row["kind"]) == (408, "screenshot") and row["local_path"].endswith("1014.jpg")
    assert db.scalar("SELECT COUNT(*) FROM image WHERE source='fancaps'") == 1


def test_shard_arithmetic():
    assert 27060000 % fancaps.N_SHARDS == 0 and 27059001 % fancaps.N_SHARDS == 1
