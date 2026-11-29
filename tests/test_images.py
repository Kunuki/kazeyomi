"""Official-image fetchers: MAL gallery parser, Danbooru official_art filtering, schema migration and upsert."""
from __future__ import annotations

from pathlib import Path

from kazeyomi import config, db
from kazeyomi.sources import images

FIX = Path(__file__).parent / "fixtures" / "mal"


def test_parse_mal_pictures_dedupes_full_size_urls():
    pics = images.parse_mal_pictures((FIX / "pics_luffy.html").read_text())
    assert len(pics) == 19
    assert all(url.startswith("https://cdn.myanimelist.net/images/characters/") for _, url in pics)
    assert len({u for _, u in pics}) == len(pics)
    assert not any("/r/" in u for _, u in pics)  # no resized thumbnails
    assert images.parse_mal_pictures("<html>No pictures</html>") == []


def test_filter_official_keeps_general_and_sensitive_only():
    posts = [
        {"id": 1, "rating": "g", "file_ext": "jpg", "large_file_url": "u1"},
        {"id": 2, "rating": "s", "file_ext": "png", "large_file_url": "u2"},
        {"id": 3, "rating": "q", "file_ext": "jpg", "large_file_url": "u3"},
        {"id": 4, "rating": "g", "file_ext": "gif", "large_file_url": "u4"},
        {"id": 5, "rating": "g", "file_ext": "jpg", "large_file_url": "u5", "is_deleted": True},
        {"id": 6, "rating": "g", "file_ext": "jpg"},
    ]
    assert [p["id"] for p in images.filter_official(posts)] == [1, 2]


def test_schema_migration_backfills_and_upsert_promotes_kind(tmp_db, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "IMAGES_DIR", tmp_path / "data" / "images")
    tmp_db.execute("INSERT INTO character(character_id, canonical_name, rank) VALUES (7, 'X', 1)")
    tmp_db.execute("INSERT INTO image(character_id, source, source_id, source_url, local_path) VALUES (7, 'danbooru', '11', 'https://cdn/11.jpg', 'data/images/7/danbooru_11.jpg')")
    tmp_db.commit()
    images.ensure_schema()
    images.ensure_schema()  # idempotent
    assert db.scalar("SELECT kind FROM image WHERE source_id='11'") == "fan_art"
    # the same post found again via official_art is promoted, not duplicated
    dest = tmp_path / "data" / "images" / "7" / "danbooru_11.jpg"
    images._insert_image(7, "danbooru", "11", "https://cdn/11.jpg", dest, "official_art", 100, 200, {"rating": "g"}, 5)
    rows = db.all_rows("SELECT kind, width, score FROM image WHERE source_id='11'")
    assert len(rows) == 1 and rows[0]["kind"] == "official_art" and rows[0]["width"] == 100 and rows[0]["score"] == 5
    images._mark(7, "mal_pics", 3, None)
    assert db.scalar("SELECT n_found FROM image_fetch WHERE character_id=7 AND source='mal_pics'") == 3
    assert images.summary()[0]["kind"] == "official_art"


def test_migration_rebuilds_unique_key_so_group_art_attaches_to_every_character(tmp_db, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "IMAGES_DIR", tmp_path / "data" / "images")
    tmp_db.executescript(
        """
        DROP TABLE image;
        CREATE TABLE image (image_id INTEGER PRIMARY KEY, character_id INTEGER NOT NULL, source TEXT NOT NULL, source_id TEXT,
            source_url TEXT NOT NULL, local_path TEXT, width INTEGER, height INTEGER, tags_json TEXT, score INTEGER, UNIQUE (source, source_url));
        INSERT INTO character(character_id, canonical_name, rank) VALUES (1, 'A', 1), (2, 'B', 2);
        INSERT INTO image(character_id, source, source_id, source_url, local_path) VALUES (1, 'danbooru', '9', 'https://cdn/9.jpg', 'data/images/1/danbooru_9.jpg');
        """
    )
    tmp_db.commit()
    images.ensure_schema()
    assert ("character_id", "source", "source_url") in images._unique_cols(db.get_conn(), "image")
    assert db.scalar("SELECT kind FROM image") == "fan_art"
    shared = tmp_path / "data" / "images" / "_shared" / "danbooru" / "9.jpg"
    images._insert_image(2, "danbooru", "9", "https://cdn/9.jpg", shared, "official_art")
    images._insert_image(1, "danbooru", "9", "https://cdn/9.jpg", shared, "official_art")
    rows = db.all_rows("SELECT character_id, kind, local_path FROM image ORDER BY character_id")
    assert [(r["character_id"], r["kind"]) for r in rows] == [(1, "official_art"), (2, "official_art")]
    assert rows[0]["local_path"] == "data/images/1/danbooru_9.jpg"  # existing file kept
    assert rows[1]["local_path"] == "data/images/_shared/danbooru/9.jpg"
    images.ensure_schema()  # second run is a no-op
    assert db.scalar("SELECT COUNT(*) FROM image") == 2
