"""The profile data set v1 (dataset/build.py): the solo rule, identity filter, screenshot cap, franchise split, the text-only
poles, and the built tables against the locked results database."""
from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from dataset import build as B

ROOT = Path(__file__).resolve().parents[1]
REPO_TABLES = ROOT / "results" / "dataset_v1"
IMAGES = ROOT / "data" / "dataset" / "v1" / "images.parquet"


# ----------------------------------------------------------------------------- solo rule


@pytest.mark.parametrize("tags, n_char, ok", [
    ("1girl solo smile", 1, True),
    ("1boy solo male_focus", 1, True),
    ("1girl smile", 1, True),  # 1girl alone counts as one person
    ("solo no_humans", 1, True),
    ("1boy 1girl solo", 1, False),  # two people
    ("2girls multiple_girls", 1, False),
    ("1girl solo multiple_boys", 1, False),
    ("6+girls", 1, False),
    ("1girl solo_focus", 1, False),
    ("everyone", 1, False),
    ("1girl group_picture", 1, False),
    ("1girl solo", 2, False),  # two character tags
    ("smile looking_at_viewer", 1, False),  # no solo / 1girl / 1boy
    ("1girl 1other", 1, False),
])
def test_tag_rule(tags, n_char, ok):
    assert B.tag_verdict(set(tags.split()), n_char)[0] is ok


def test_no_tags_means_no_tag_verdict():
    assert B.tag_verdict(None, None) == (None, None)


def test_solo_needs_one_face_agreeing_tags_and_one_linked_character():
    assert B.solo_verdict(1, True, 1) is True
    assert B.solo_verdict(1, None, 1) is True  # MAL / AniList: no tags, the face count decides
    assert B.solo_verdict(2, True, 1) is False
    assert B.solo_verdict(0, None, 1) is False
    assert B.solo_verdict(1, False, 1) is False
    assert B.solo_verdict(1, True, 2) is False  # the same picture is linked to two characters
    assert B.solo_verdict(None, True, 1) is None  # never face-checked


# ----------------------------------------------------------------------------- identity filter and screenshot cap


def _pictures(rows):
    return pl.DataFrame(rows, schema={"image_id": pl.Int64, "character_id": pl.Int64, "kind": pl.Utf8, "local_path": pl.Utf8,
                                      "tags_solo": pl.Boolean, "tags_reason": pl.Utf8, "n_linked_characters": pl.Int64,
                                      "n_faces": pl.Int64, "identity": pl.Utf8}, orient="row")


def test_rules_identity_filter_and_reasons():
    df = B.apply_rules(_pictures([
        (1, 10, "official_art", "a.jpg", None, None, 1, 1, "matched"),
        (2, 10, "official_art", "b.jpg", None, None, 1, 1, "dropped"),
        (3, 10, "official_art", "c.jpg", None, None, 1, 1, "noref"),
        (4, 10, "official_art", "d.jpg", None, None, 1, 1, None),
        (5, 10, "official_art", "e.jpg", False, "tags 2girls multiple_girls", 1, 1, "matched"),
        (6, 10, "official_art", "f.jpg", True, None, 1, 2, "matched"),
        (7, 10, "official_art", "g.jpg", None, None, 1, None, None),
        (8, 10, "official_art", "h.jpg", True, None, 2, 1, "matched"),
        (9, 10, "official_art", "missing.jpg", None, None, 1, 1, "matched"),
    ]), file_exists=lambda p: p != "missing.jpg").sort("image_id")
    assert df["usable"].to_list() == [True] + [False] * 8
    assert df["reason"].to_list() == [None, "identity dropped", "identity noref", "identity not checked", "not solo: tags 2girls multiple_girls",
                                      "not solo: 2 faces", "no face detection", "not solo: linked to 2 characters", "file missing"]


def test_screenshot_cap_is_fixed_by_the_seed_and_only_counts_eligible_screenshots():
    rows = [(i, 1, "screenshot", f"{i}.jpg", True, None, 1, 1, "matched") for i in range(160)]
    rows += [(1000 + i, 1, "screenshot", "x.jpg", True, None, 1, 1, "dropped") for i in range(20)]  # not eligible: never capped
    rows += [(2000 + i, 1, "official_art", "o.jpg", None, None, 1, 1, "matched") for i in range(200)]  # official art: never capped
    rows += [(3000 + i, 2, "screenshot", "y.jpg", True, None, 1, 1, "matched") for i in range(5)]
    a = B.apply_rules(_pictures(rows), cap=150, seed=7)
    b = B.apply_rules(_pictures(list(reversed(rows))), cap=150, seed=7)
    c = B.apply_rules(_pictures(rows), cap=150, seed=8)
    kept = lambda d: set(d.filter(pl.col("usable") & (pl.col("kind") == "screenshot"))["image_id"].to_list())  # noqa: E731
    assert len(kept(a).intersection(range(160))) == 150
    assert set(range(3000, 3005)) <= kept(a)
    assert kept(a) == kept(b)  # row order does not matter
    assert kept(a) != kept(c)  # the seed does
    assert a.filter(pl.col("capped"))["image_id"].is_in(list(range(160))).all()
    assert a.filter(pl.col("kind") == "official_art")["usable"].all()


# ----------------------------------------------------------------------------- split by franchise


def test_split_by_franchise():
    franchise = {c: f"fr{c % 50}" for c in range(1000)}
    test_reason = {"fr0": "held out", "fr1": "the reviewer's focus show"}
    fs = B.assign_splits(franchise, test_reason, val_share=0.10)
    assert fs["fr0"][0] == "test" and fs["fr1"] == ("test", "the reviewer's focus show")
    assert sum(1 for s, _ in fs.values() if s == "validation") == round(0.10 * 48)
    assert fs == B.assign_splits(dict(reversed(list(franchise.items()))), test_reason, val_share=0.10)  # deterministic
    split_of = {c: fs[k][0] for c, k in franchise.items()}
    for key in set(franchise.values()):  # a franchise never sits in two splits
        assert len({split_of[c] for c, k in franchise.items() if k == key}) == 1


# ----------------------------------------------------------------------------- text-only poles


def test_text_only_poles_invert_the_noisy_or():
    rng = np.random.default_rng(0)
    cids, facets = [1, 2, 3], ["warmth", "energy"]
    Ht = rng.uniform(0, 0.9, (3, 2))
    Lt = rng.uniform(0, 0.9, (3, 2))
    items = pl.DataFrame({"character_id": [1, 1, 2, 3], "facet": ["warmth", "warmth", "energy", "warmth"], "pole": ["high", "high", "low", "high"],
                          "source": ["image_x_female", "danbooru_tag", "image_x_female", "image_y_male"], "strength": [0.6, 0.8, 0.5, 0.9]})
    rel = {"image_x_female": 0.2, "image_y_male": 0.1}
    H, L = Ht.copy(), Lt.copy()
    H[0, 0] = 1 - (1 - Ht[0, 0]) * (1 - 0.2 * 0.6) * (1 - 0.5 * 0.8)  # danbooru_tag: the fuser's default reliability 0.5
    L[1, 1] = 1 - (1 - Lt[1, 1]) * (1 - 0.2 * 0.5)
    H[2, 0] = 1 - (1 - Ht[2, 0]) * (1 - 0.1 * 0.9)
    Hr, Lr = B.text_only_poles(H, L, items, rel, cids, facets)
    assert np.allclose(Hr, Ht) and np.allclose(Lr, Lt)


# ----------------------------------------------------------------------------- the built tables


def _built():
    if not (REPO_TABLES / "labels.parquet").exists():
        pytest.skip("data set not built")
    return (pl.read_parquet(REPO_TABLES / "labels.parquet"), pl.read_parquet(REPO_TABLES / "characters.parquet"),
            pl.read_parquet(REPO_TABLES / "splits.parquet"))


def test_label_shapes():
    labels, chars, splits = _built()
    res = sqlite3.connect(f"file:{ROOT / 'results' / 'kazeyomi.sqlite'}?mode=ro", uri=True)
    facets = [r[0] for r in res.execute("SELECT facet FROM facet ORDER BY ord")]
    types = [r[0] for r in res.execute("SELECT type FROM dere_type ORDER BY ord")]
    n = res.execute("SELECT COUNT(*) FROM character").fetchone()[0]
    assert labels.height == chars.height == n and labels["character_id"].n_unique() == n
    fused = [c for c in labels.columns if c.startswith("fused_")]
    text = [c for c in labels.columns if c.startswith("text_") and c.endswith(("_high", "_low"))]
    dere = [c for c in labels.columns if c.startswith("dere_") and not c.startswith("dere_pct_")]
    assert len(facets) == 28 and len(fused) == 56 and len(text) == 56 and len(dere) == len(types) == 16
    for c in fused + text + dere:
        v = labels[c]
        assert v.null_count() == 0 and v.min() >= 0 and v.max() <= 1, c
    assert set(chars["split"].unique()) == {"train", "validation", "test"}
    assert set(chars["presentation"].unique()) <= {"female", "male"}
    assert splits["franchise"].n_unique() == splits.height  # one split per franchise
    assert chars.join(splits, on="franchise").filter(pl.col("split") != pl.col("split_right")).height == 0


def test_labels_equal_the_results_database():
    labels, chars, _ = _built()
    res = sqlite3.connect(f"file:{ROOT / 'results' / 'kazeyomi.sqlite'}?mode=ro", uri=True)
    random.seed(1)
    sample = random.sample(labels["character_id"].to_list(), 20)
    lab = {r["character_id"]: r for r in labels.filter(pl.col("character_id").is_in(sample)).iter_rows(named=True)}
    ch = {r["character_id"]: r for r in chars.filter(pl.col("character_id").is_in(sample)).iter_rows(named=True)}
    facets = [r[0] for r in res.execute("SELECT facet FROM facet ORDER BY ord")]
    for c in sample:
        fs = {f: (h, lo) for f, h, lo in res.execute("SELECT facet, high, low FROM facet_score WHERE character_id=?", (c,))}
        for f in facets:
            h, lo = fs.get(f, (0.0, 0.0))
            assert lab[c][f"fused_{f}_high"] == h and lab[c][f"fused_{f}_low"] == lo
        ds = dict(res.execute("SELECT type, score FROM dere_score WHERE character_id=?", (c,)).fetchall())
        for (t,) in res.execute("SELECT type FROM dere_type"):
            assert lab[c][f"dere_{B.col_safe(t)}"] == ds.get(t, 0.0)
        top, shape, npr = res.execute("SELECT top_type, shape, n_pronounced FROM personality WHERE character_id=?", (c,)).fetchone()
        assert (lab[c]["top_type"], lab[c]["profile_shape"], lab[c]["n_pronounced"]) == (top, shape, npr)
        p, state, call, pres, pics, share = res.execute("SELECT p, state, call, presented, pictures, fan_share FROM loli_design WHERE character_id=?", (c,)).fetchone()
        assert (lab[c]["loli_p"], lab[c]["loli_state"], lab[c]["loli_call"], lab[c]["loli_pictures_read"], lab[c]["loli_fan_share"]) == (p, state, call, pics, share)
        assert ch[c]["presentation"] == pres
        assert ch[c]["name"] == res.execute("SELECT name FROM character WHERE character_id=?", (c,)).fetchone()[0]


def test_text_only_poles_match_the_locked_text_only_array():
    labels, _, _ = _built()
    scratch = ROOT / "data" / "scratch" / "dere"
    if not (scratch / "facet_evidence_textonly.npy").exists():
        pytest.skip("pipeline working data not present")
    cids = json.loads((scratch / "char_ids.json").read_text())
    facets = json.loads((scratch / "facet_evidence_meta.json").read_text())["facets"]
    T = np.load(scratch / "facet_evidence_textonly.npy")
    lab = labels.join(pl.DataFrame({"character_id": cids, "_i": list(range(len(cids)))}), on="character_id").sort("_i")
    for k, f in enumerate(facets):
        d = (lab[f"text_{f}_high"] - lab[f"text_{f}_low"]).to_numpy() - T[:, k]
        assert np.abs(d).max() <= 1.001e-3, f  # 3-decimal rounding of each pole


def test_usable_pictures_obey_the_rules():
    if not IMAGES.exists():
        pytest.skip("local picture table not built")
    img = pl.read_parquet(IMAGES)
    u = img.filter(pl.col("usable"))
    assert u.height > 0
    assert (u["n_faces"] == 1).all() and (u["identity"] == "matched").all() and (u["n_linked_characters"] == 1).all()
    assert u.filter(pl.col("tags_solo") == False).height == 0  # noqa: E712
    assert u["face_x1"].null_count() == 0  # every usable picture has a face box
    assert u.filter(pl.col("kind") == "screenshot").group_by("character_id").len()["len"].max() <= B.SCREENSHOT_CAP
    assert img.filter(~pl.col("usable"))["reason"].null_count() == 0
    _, chars, _ = _built()
    assert u.join(chars, on="character_id").group_by("franchise").agg(pl.col("split").n_unique())["split"].max() == 1
