"""Build the profile data set v1 from the locked results (no model is fitted here).

One script, read-only on every input. Writes
  results/dataset_v1/characters.parquet  one row per character: name, presentation, franchise, split
  results/dataset_v1/labels.parquet      one row per character: fused and text-only facet poles, dere scores, profile, loli / shota
  results/dataset_v1/splits.parquet      one row per franchise: split and why
  data/dataset/v1/images.parquet         one row per picture of a scored character: features, the solo / identity / cap rules, usable
  data/dataset/v1/summary.json           every count the data card quotes
  data/dataset/v1/contact_train.jpg      200 random usable training pictures, face box drawn, to eyeball the solo rule

Inputs (all opened read-only): results/kazeyomi.sqlite (the locked results), data/db/anime.sqlite (pictures, tags, fancaps
links), the locked pipeline's working data under data/scratch/dere/ (WD-EVA02 embedding index, face detections, the v3
identity check, the franchise split, the evidence arrays, the picture-only loli score) and pipeline/focus_shows.json.
The data card is dataset/README.md.

usage: uv run kazeyomi dataset            (or: uv run python dataset/build.py [--no-contact])
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # importing the locked pipeline's loaders must not leave __pycache__ in pipeline/

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from kazeyomi import config  # noqa: E402

VERSION = "v1"
SEED = 20261201
SCREENSHOT_CAP = 150  # usable screenshots per character (random, fixed seed, after the solo and identity rules)
VAL_SHARE = 0.10  # share of the non-test franchises that become validation (hash of the franchise key)
VAL_SALT = "kazeyomi_dataset_v1:validation:"
PRONOUNCED = 0.7

SCRATCH = config.DATA_DIR / "scratch" / "dere"
OUT_LOCAL = config.DATA_DIR / "dataset" / VERSION
OUT_REPO = config.RESULTS_DIR / f"dataset_{VERSION}"
EMB_STORES = ("wd_eva02_mps", "danbooru_solo")  # WD-EVA02 pre-logits; the first store wins for a picture in both
FEATURES = config.DATA_DIR / "dataset" / "features"  # checks the data set added itself (dataset/features.py), never the locked data
FEATURE_STORE = "dataset_features"  # emb_store name of the embeddings under FEATURES / "emb"
TAGGER_SOLO_MIN = 0.5  # untagged pictures (MAL, AniList): the WD-EVA02 tagger's own `solo` probability stands in for the tags


def emb_file(store: str, shard: int) -> Path:
    """The .npy file that holds a picture's WD-EVA02 pre-logits (row emb_row)."""
    base = FEATURES / "emb" if store == FEATURE_STORE else SCRATCH / "emb" / store
    return base / f"emb_{int(shard):04d}.npy"

# ----------------------------------------------------------------------------- the solo rule (one character per picture)

# Danbooru people-count tags (also emitted by the WD tagger on screenshots): how many people each one claims
_COUNT = re.compile(r"^(\d)(\+?)(girls?|boys?|others?)$")
MULTIPLE_PEOPLE = {"multiple_girls", "multiple_boys", "multiple_others"}
# tags that say more than one character is shown (or a group / pair / the focus of several)
MULTI_TAGS = {
    "everyone", "group_picture", "group_hug", "group_pose", "group_profile", "group_battle", "group_cosplay", "group_nudity",
    "group_costume_switch", "crowd", "couple", "hetero", "yuri", "yaoi", "twins", "siblings", "sisters", "brothers", "solo_focus",
    "dual_persona", "multiple_persona", "clone", "multiple_crossover", "multiple_riders",
}


def people_from_tags(tags: set[str]) -> int:
    """People the count tags claim: 1girl / 1boy / 1other count 1 each, 2girls 2, 6+girls 6, multiple_girls at least 2."""
    n = 0
    for t in tags:
        m = _COUNT.match(t)
        if m:
            n += int(m.group(1))
        elif t in MULTIPLE_PEOPLE:
            n += 2
    return n


def tag_verdict(general: set[str] | None, n_character_tags: int | None) -> tuple[bool | None, str | None]:
    """Do the tags agree that exactly one character is shown? (None, None) when the picture has no tags (MAL / AniList).
    Agree = (`solo`, or the count tags name exactly one person: 1girl / 1boy / 1other alone), the count tags claim at most one
    person (`1girl 1boy` together is two), no multi-character tag (MULTI_TAGS, 2girls ... 6+boys, multiple_girls ...), and at most
    one character tag (Danbooru: exactly one; screenshots: the tagger's character tags, 0 or 1)."""
    if general is None:
        return None, None
    multi = sorted(general & MULTI_TAGS)
    if multi:
        return False, "tag " + multi[0]
    n = people_from_tags(general)
    if n > 1:
        cnt = sorted(t for t in general if _COUNT.match(t) or t in MULTIPLE_PEOPLE)
        return False, "tags " + " ".join(cnt)
    if "solo" not in general and n != 1:
        return False, "no solo / 1girl / 1boy tag"
    if n_character_tags is not None and n_character_tags > 1:
        return False, f"{n_character_tags} character tags"
    return True, None


def solo_verdict(n_faces: int | None, tags_ok: bool | None, n_linked: int) -> bool | None:
    """Solo = the face detector found exactly one face AND the tags (where they exist) agree AND the picture is linked to one
    character only. None when the picture was never face-checked."""
    if n_faces is None:
        return None
    return bool(n_faces == 1 and tags_ok is not False and n_linked == 1)


# ----------------------------------------------------------------------------- caps and splits


def cap_screenshots(df: pl.DataFrame, cap: int = SCREENSHOT_CAP, seed: int = SEED) -> pl.DataFrame:
    """Add `capped`: True for screenshots beyond `cap` per character among those that passed the solo and identity rules
    (`eligible`). The kept ones are a random sample: SHA-256 of (seed, image_id) orders each character's screenshots, so the
    sample is fixed by the seed and does not depend on row order or library versions."""
    elig = df.filter(pl.col("eligible") & (pl.col("kind") == "screenshot")).select("image_id", "character_id")
    keys = [hashlib.sha256(f"{seed}:{i}".encode()).hexdigest() for i in elig["image_id"].to_list()]
    elig = elig.with_columns(pl.Series("_k", keys, dtype=pl.Utf8)).with_columns(pl.col("_k").rank("ordinal").over("character_id").alias("_r"))
    drop = elig.filter(pl.col("_r") > cap)["image_id"].to_list()
    return df.with_columns(pl.col("image_id").is_in(drop).alias("capped"))


def val_hash(key: str, salt: str = VAL_SALT) -> float:
    return int(hashlib.sha256((salt + key).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def assign_splits(franchise_of: dict[int, str], test_reason: dict[str, str], val_share: float = VAL_SHARE) -> dict[str, tuple[str, str]]:
    """{franchise: (split, reason)}. Test = every franchise in test_reason (held-out and the reviewer's shows); validation = the
    round(val_share * n) remaining franchises with the smallest salted hash (a fixed, seeded draw that does not look at any
    result); the rest is train. A character has one franchise, so it lands in exactly one split."""
    keys = sorted(set(franchise_of.values()))
    rest = sorted((k for k in keys if k not in test_reason), key=val_hash)
    val = set(rest[: int(round(val_share * len(rest)))])
    out = {}
    for key in keys:
        if key in test_reason:
            out[key] = ("test", test_reason[key])
        elif key in val:
            out[key] = ("validation", f"seeded draw of {val_share:.0%} of the other franchises")
        else:
            out[key] = ("train", "remaining franchises")
    return out


# ----------------------------------------------------------------------------- labels


def text_only_poles(H: np.ndarray, L: np.ndarray, items: pl.DataFrame, reliability: dict, cids: list[int], facets: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Text-only pole evidence (bios + episode summaries) from the fused poles. The locked fusion (11_evidence_fuse.py) is a
    noisy-OR, so 1 - fused = (1 - text) * (1 - non-text) per pole, where non-text = picture items (12_evidence_image.py) and fan
    tag items (12b_evidence_tags.py) weighted by their reliability exactly as the fuser weights them. Inverting gives the text-only
    pole. The fuser saved only text-high minus text-low (facet_evidence_textonly.npy); the caller checks the difference against it."""
    pos = {c: i for i, c in enumerate(cids)}
    fpos = {f: i for i, f in enumerate(facets)}
    keep_h = np.ones(H.shape, dtype=np.float64)
    keep_l = np.ones(L.shape, dtype=np.float64)
    for c, f, pole, src, s in items.select("character_id", "facet", "pole", "source", "strength").iter_rows():
        i, k = pos.get(c), fpos.get(f)
        if i is None or k is None:
            continue
        default = 0.5 if src == "danbooru_tag" else 1.0  # the fuser's defaults (--tag-reliability 0.5 in the locked run)
        r = float(reliability.get(src, reliability.get(src.split("_")[0], default)))
        w = min(1.0, max(0.0, r * float(s)))
        (keep_h if pole == "high" else keep_l)[i, k] *= 1.0 - w
    Ht = 1.0 - (1.0 - H.astype(np.float64)) / keep_h
    Lt = 1.0 - (1.0 - L.astype(np.float64)) / keep_l
    return np.clip(Ht, 0.0, 1.0), np.clip(Lt, 0.0, 1.0)


def col_safe(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def _ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def log(msg: str, *args) -> None:
    print(time.strftime("%H:%M:%S"), msg % args if args else msg, flush=True)


def build_labels(res: sqlite3.Connection) -> tuple[pl.DataFrame, dict]:
    """labels.parquet: dense, one row per character of the results DB (absent facet / dere rows read as 0)."""
    cids = json.loads((SCRATCH / "char_ids.json").read_text())
    facets_db = [r[0] for r in res.execute("SELECT facet FROM facet ORDER BY ord")]
    facets = json.loads((SCRATCH / "facet_evidence_meta.json").read_text())["facets"]
    if facets != facets_db:
        raise SystemExit("facet order of the evidence arrays differs from the results DB")
    res_ids = sorted(r[0] for r in res.execute("SELECT character_id FROM character"))
    if sorted(cids) != res_ids:
        raise SystemExit("char_ids.json and the results DB list different characters")
    pos = {c: i for i, c in enumerate(cids)}
    fpos = {f: i for i, f in enumerate(facets)}
    n, k = len(cids), len(facets)
    # fused poles: the locked result as published (results DB, 3 decimals)
    Hf = np.zeros((n, k))
    Lf = np.zeros((n, k))
    for c, f, h, lo in res.execute("SELECT character_id, facet, high, low FROM facet_score"):
        Hf[pos[c], fpos[f]] = h
        Lf[pos[c], fpos[f]] = lo
    # text-only poles from the locked arrays
    H = np.load(SCRATCH / "facet_evidence_high.npy")
    L = np.load(SCRATCH / "facet_evidence_low.npy")
    T = np.load(SCRATCH / "facet_evidence_textonly.npy")
    if max(np.abs(np.round(H, 3) - Hf).max(), np.abs(np.round(L, 3) - Lf).max()) > 1.001e-3:
        raise SystemExit("facet_evidence_high/low.npy do not match the results DB")
    items = pl.concat([pl.read_parquet(SCRATCH / "evidence_image.parquet").select("character_id", "facet", "pole", "source", "strength"),
                       pl.read_parquet(SCRATCH / "evidence_tags.parquet").select("character_id", "facet", "pole", "source", "strength")])
    rel = json.loads((SCRATCH / "evidence_reliability.json").read_text())
    Ht, Lt = text_only_poles(H, L, items, rel, cids, facets)
    err = float(np.abs((Ht - Lt) - T.astype(np.float64)).max())
    if err > 1e-5:
        raise SystemExit(f"text-only reconstruction differs from facet_evidence_textonly.npy by {err:.2g}")
    Ht = np.array([[round(float(v), 3) for v in row] for row in Ht])
    Lt = np.array([[round(float(v), 3) for v in row] for row in Lt])
    cols: dict[str, object] = {"character_id": cids}
    for j, f in enumerate(facets):
        cols[f"fused_{f}_high"] = Hf[:, j]
        cols[f"fused_{f}_low"] = Lf[:, j]
    for j, f in enumerate(facets):
        cols[f"text_{f}_high"] = Ht[:, j]
        cols[f"text_{f}_low"] = Lt[:, j]
    types = [r[0] for r in res.execute("SELECT type FROM dere_type ORDER BY ord")]
    D = np.zeros((n, len(types)))
    P = np.zeros((n, len(types)))
    tpos = {t: i for i, t in enumerate(types)}
    for c, t, s, p in res.execute("SELECT character_id, type, score, pct FROM dere_score"):
        D[pos[c], tpos[t]] = s
        P[pos[c], tpos[t]] = p or 0.0
    for j, t in enumerate(types):
        cols[f"dere_{col_safe(t)}"] = D[:, j]
    for j, t in enumerate(types):
        cols[f"dere_pct_{col_safe(t)}"] = P[:, j]
    lab = pl.DataFrame(cols)
    pers = pl.DataFrame(res.execute("SELECT character_id, top_type, top_score, second_type, second_score, shape, n_pronounced FROM personality").fetchall(),
                        schema=["character_id", "top_type", "top_score", "second_type", "second_score", "profile_shape", "n_pronounced"], orient="row")
    loli = pl.DataFrame(res.execute("SELECT character_id, p, state, call, recorded_gender, crossing, pictures, fan_posts, fan_tagged, fan_share FROM loli_design").fetchall(),
                        schema=["character_id", "loli_p", "loli_state", "loli_call", "loli_recorded_gender", "loli_crossing", "loli_pictures_read",
                                "loli_fan_posts", "loli_fan_tagged", "loli_fan_share"], orient="row")
    fprior = json.loads((SCRATCH / "loli_v3" / "design_Fprior.json").read_text())
    po = pl.DataFrame({"character_id": cids, "loli_picture_only_p": [(fprior.get(str(c)) or {}).get("p_design") for c in cids]},
                      schema={"character_id": pl.Int64, "loli_picture_only_p": pl.Float64})
    lab = lab.join(pers, on="character_id", how="left").join(loli, on="character_id", how="left").join(po, on="character_id", how="left")
    lab = lab.with_columns(pl.col("loli_crossing").cast(pl.Boolean))
    info = {"facets": facets, "dere_types": types, "text_only_max_error_vs_locked_array": err,
            "cells_where_text_differs_from_fused": int(((np.abs(Ht - Hf) > 1e-9) | (np.abs(Lt - Lf) > 1e-9)).sum())}
    return lab.sort("character_id"), info


# ----------------------------------------------------------------------------- characters and splits


def build_characters(res: sqlite3.Connection) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    split = json.loads((SCRATCH / "loli_v3" / "split.json").read_text())
    franchise = {int(c): k for c, k in split["franchise"].items()}
    held_keys = {franchise[c] for c in split["holdout"]}
    # the reviewer's focus and contrast shows: every franchise in which a listed character sits (results show_character), plus the
    # franchises of every character credited in an anime matching focus_shows.json
    role_keys: dict[str, set[str]] = {"focus": set(), "contrast": set()}
    for c, role in res.execute("SELECT sc.character_id, s.role FROM show_character sc JOIN show s USING(show_id)"):
        if c in franchise:
            role_keys[role].add(franchise[c])
    shows = json.loads((ROOT / "pipeline" / "focus_shows.json").read_text())["shows"]
    for show in shows:
        role = show.get("role", "focus")
        for pat in show["patterns"]:
            for (c,) in res.execute("SELECT DISTINCT ca.character_id FROM character_anime ca JOIN anime a USING(anime_id) "
                                    "WHERE lower(a.title) LIKE ? OR lower(a.title_english) LIKE ?", (pat, pat)):
                if c in franchise:
                    role_keys[role].add(franchise[c])
    test_reason: dict[str, str] = {}
    for key in held_keys:
        test_reason[key] = "held out (loli v3 split, franchise hash)"
    for key in role_keys["contrast"]:
        test_reason[key] = "the reviewer's contrast show"
    for key in role_keys["focus"]:
        test_reason[key] = "the reviewer's focus show"
    added = sorted((role_keys["focus"] | role_keys["contrast"]) - held_keys)
    fs = assign_splits(franchise, test_reason)
    rows = res.execute("SELECT c.character_id, c.name, l.presented FROM character c JOIN loli_design l USING(character_id) ORDER BY c.character_id").fetchall()
    chars = pl.DataFrame(rows, schema=["character_id", "name", "presentation"], orient="row").with_columns(
        pl.col("character_id").replace_strict(franchise, return_dtype=pl.Utf8).alias("franchise"))
    chars = chars.with_columns(pl.col("franchise").replace_strict({k: v[0] for k, v in fs.items()}, return_dtype=pl.Utf8).alias("split"))
    splits = pl.DataFrame([(k, s, r) for k, (s, r) in fs.items()], schema=["franchise", "split", "reason"], orient="row")
    info = {"held_out_franchises_v3": len(held_keys), "focus_franchises": sorted(role_keys["focus"]), "contrast_franchises": sorted(role_keys["contrast"]),
            "show_franchises_added_beyond_v3_holdout": added}
    return chars, splits, info


# ----------------------------------------------------------------------------- pictures


def _wd_character_tags() -> set[str]:
    """Character tags of the WD tagger vocabulary (category 4), to count character tags in screenshot tags. Local cache only."""
    from huggingface_hub import hf_hub_download

    p = hf_hub_download("SmilingWolf/wd-eva02-large-tagger-v3", "selected_tags.csv", local_files_only=True)
    import csv

    with open(p, newline="") as fh:
        return {r["name"] for r in csv.DictReader(fh) if r["category"] == "4"}


def _face_detections() -> pl.DataFrame:
    """Our face detections (imgutils detect_faces, as run by the locked pipeline): 23_parts.py (official art) and 101_v3_identity.py
    (official art and screenshots the parts pass skipped). One row per image: n_faces and the dominant face box (expanded 8%)."""
    rows = []
    for pattern, src in (("parts/index_*.parquet", "23_parts"), ("loli_v3/parts_ccip/index_v3_*.parquet", "101_v3_identity")):
        for p in sorted(SCRATCH.glob(pattern)):
            ix = pl.read_parquet(p, columns=["image_id", "boxes"])
            for iid, bj in ix.iter_rows():
                b = json.loads(bj)
                f = b.get("face")
                rows.append((iid, int(b.get("n_faces", 0)), *(f if f else (None,) * 4), src))
    det = pl.DataFrame(rows, schema={"image_id": pl.Int64, "n_faces": pl.Int64, "det_x1": pl.Int64, "det_y1": pl.Int64, "det_x2": pl.Int64,
                                     "det_y2": pl.Int64, "face_pass": pl.Utf8}, orient="row")
    if det["image_id"].n_unique() != det.height:  # an image in both passes: keep the parts pass (it is the one the identity pass read)
        det = det.unique("image_id", keep="first")
    return det


def _identity() -> pl.DataFrame:
    """The v3 identity check (101_v3_identity.py re-running 25_parts_ccip.pass_identity over every face-checked picture)."""
    ident = pl.read_parquet(SCRATCH / "loli_v3" / "parts_ccip" / "identity.parquet")
    box = ident["box"].to_list()
    return pl.DataFrame({
        "image_id": ident["image_id"], "identity": ident["matched"], "identity_dist": ident["best_dist"],
        "id_x1": [b[0] if b else None for b in box], "id_y1": [b[1] if b else None for b in box],
        "id_x2": [b[2] if b else None for b in box], "id_y2": [b[3] if b else None for b in box],
    }, schema_overrides={"id_x1": pl.Int64, "id_y1": pl.Int64, "id_x2": pl.Int64, "id_y2": pl.Int64})


def _embedding_index(use_features: bool = True) -> pl.DataFrame:
    """Where each picture's WD-EVA02 pre-logits (1024-d, float16) are stored: data/scratch/dere/emb/<emb_store>/emb_<shard>.npy row
    <row>. Two stores, same model and preprocessing: wd_eva02_mps (20_embed_images.py) and danbooru_solo (64_embed_solo.py)."""
    import importlib

    sys.path.insert(0, str(ROOT / "pipeline"))
    try:
        imgfeat = importlib.import_module("imgfeat")  # the locked loader (import only)
        parts = [imgfeat.index(store).select(pl.col("image_id").cast(pl.Int64), pl.lit(store).alias("emb_store"), pl.col("shard").cast(pl.Int64).alias("emb_shard"),
                                             pl.col("row").cast(pl.Int64).alias("emb_row")) for store in EMB_STORES]
    finally:
        sys.path.remove(str(ROOT / "pipeline"))
    fe = sorted((FEATURES / "emb").glob("index_*.parquet")) if use_features else []
    if fe:
        parts.append(pl.concat([pl.read_parquet(p) for p in fe]).select(pl.col("image_id").cast(pl.Int64), pl.lit(FEATURE_STORE).alias("emb_store"),
                                                                          pl.col("shard").cast(pl.Int64).alias("emb_shard"), pl.col("row").cast(pl.Int64).alias("emb_row")))
    return pl.concat(parts).unique("image_id", keep="first")  # a picture is in one store only (64 skipped what 20 had embedded)


def _feature_checks() -> pl.DataFrame | None:
    """Face detection and identity verdicts added by dataset/features.py (pictures the locked pipeline never checked)."""
    parts = sorted((FEATURES / "faces").glob("faces_*.parquet"))
    if not parts:
        return None
    f = pl.concat([pl.read_parquet(p) for p in parts]).filter(pl.col("n_faces").is_not_null()).unique("image_id", keep="first")
    return f.select("image_id", pl.col("n_faces").alias("f_n_faces"), *[pl.col(f"face_{c}").alias(f"f_{c}") for c in ("x1", "y1", "x2", "y2")],
                    pl.col("identity").alias("f_identity"), pl.col("identity_dist").alias("f_identity_dist"))


def tagger_solo(df: pl.DataFrame) -> np.ndarray:
    """The WD-EVA02 tagger's `solo` probability from each picture's stored embedding (its classification head applied to the
    pre-logits, weights from the local cache); NaN without an embedding."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    import csv

    repo = "SmilingWolf/wd-eva02-large-tagger-v3"
    with open(hf_hub_download(repo, "selected_tags.csv", local_files_only=True), newline="") as fh:
        j = [r["name"] for r in csv.DictReader(fh)].index("solo")
    with safe_open(hf_hub_download(repo, "model.safetensors", local_files_only=True), framework="np") as fh:
        w, b = fh.get_tensor("head.weight")[j].astype(np.float64), float(fh.get_tensor("head.bias")[j])
    out = np.full(df.height, np.nan)
    sub = df.with_row_index("_i").filter(pl.col("emb_shard").is_not_null())
    for (store, shard), g in sub.group_by(["emb_store", "emb_shard"]):
        E = np.load(emb_file(store, shard), mmap_mode="r")
        x = np.asarray(E[g["emb_row"].to_numpy()], dtype=np.float64)
        out[g["_i"].to_numpy()] = 1.0 / (1.0 + np.exp(-(x @ w + b)))
    return out


def build_images(main_db: Path, cids: set[int], check_files: bool = True, use_features: bool = True) -> pl.DataFrame:
    con = _ro(main_db)
    log("pictures: reading the image table")
    q = ("SELECT image_id, character_id, kind, source, source_id, local_path, source_url, width, height, tags_json FROM image "
         "WHERE kind IN ('official_art', 'fan_art', 'screenshot')")
    raw = [r for r in con.execute(q) if r[1] in cids]
    linked: dict[tuple[str, str], set[int]] = {}
    for src, url, c in con.execute("SELECT source, source_url, character_id FROM image"):
        linked.setdefault((src, url), set()).add(c)
    fc = {r[0]: (r[1], r[2]) for r in con.execute("SELECT id, rating, face_count FROM fancaps_image")}
    con.close()
    char_tags = _wd_character_tags()
    recs = []
    for iid, c, kind, src, sid, lp, url, w, h, tj in raw:
        t = json.loads(tj) if tj else None
        general = set((t.get("general") or "").split()) if t else None
        rating = None
        n_char = None
        n_prov = None
        if src == "danbooru" and t is not None:
            n_char = len((t.get("character") or "").split())
            rating = t.get("rating")
        elif src == "fancaps" and general is not None:
            n_char = len(general & char_tags)
            general = general - char_tags
            fr = fc.get(int(sid)) if sid and str(sid).isdigit() else None
            if fr:
                rating = {"general": "g", "sensitive": "s"}.get(fr[0], fr[0])
                n_prov = fr[1]
        ok, why = tag_verdict(general, n_char)
        recs.append((iid, c, kind, src, lp, url, w, h, rating, ok, why, n_char, len(linked.get((src, url), {c})), n_prov))
    df = pl.DataFrame(recs, schema={"image_id": pl.Int64, "character_id": pl.Int64, "kind": pl.Utf8, "source": pl.Utf8, "local_path": pl.Utf8,
                                    "source_url": pl.Utf8, "width": pl.Int64, "height": pl.Int64, "rating": pl.Utf8, "tags_solo": pl.Boolean,
                                    "tags_reason": pl.Utf8, "n_character_tags": pl.Int64, "n_linked_characters": pl.Int64,
                                    "n_faces_provider": pl.Int64}, orient="row")
    log("pictures: %d rows; joining embeddings, face detections and the identity check", df.height)
    df = df.join(_embedding_index(use_features), on="image_id", how="left").join(_face_detections(), on="image_id", how="left").join(_identity(), on="image_id", how="left")
    fc = _feature_checks() if use_features else None
    if fc is not None:  # pictures the locked pipeline never checked: the data set's own checks (same detector, locked references)
        df = df.join(fc, on="image_id", how="left").with_columns(
            pl.coalesce("n_faces", "f_n_faces").alias("n_faces"),
            pl.when(pl.col("face_pass").is_null() & pl.col("f_n_faces").is_not_null()).then(pl.lit("dataset_features")).otherwise(pl.col("face_pass")).alias("face_pass"),
            pl.coalesce("identity", "f_identity").alias("identity"), pl.coalesce("identity_dist", "f_identity_dist").alias("identity_dist"),
            *[pl.coalesce(f"det_{c}", f"f_{c}").alias(f"det_{c}") for c in ("x1", "y1", "x2", "y2")],
            *[pl.when(pl.col("f_identity") == "matched").then(pl.col(f"f_{c}")).otherwise(pl.col(f"id_{c}")).alias(f"id_{c}") for c in ("x1", "y1", "x2", "y2")],
        ).drop([c for c in df.join(fc, on="image_id", how="left").columns if c.startswith("f_")])
        log("pictures: %d checks added by dataset/features.py", fc.height)
    # untagged pictures (MAL, AniList): the tagger's own solo prediction stands in for the tags
    p_solo = tagger_solo(df)
    df = df.with_columns(pl.Series("tagger_p_solo", np.round(p_solo, 4)))
    untagged = pl.col("tags_solo").is_null() & pl.col("tagger_p_solo").is_not_nan() & pl.col("source").is_in(["mal", "anilist"])
    df = df.with_columns(
        pl.when(untagged).then(pl.col("tagger_p_solo") >= TAGGER_SOLO_MIN).otherwise(pl.col("tags_solo")).alias("tags_solo"),
        pl.when(untagged & (pl.col("tagger_p_solo") < TAGGER_SOLO_MIN)).then(pl.lit(f"tagger: solo p < {TAGGER_SOLO_MIN}")).otherwise(pl.col("tags_reason")).alias("tags_reason"),
        untagged.alias("tags_from_tagger"),
    )
    df = df.with_columns(
        pl.col("emb_shard").is_not_null().alias("has_embedding"),
        # the verified face where the identity check matched one, else the detector's dominant face
        *[pl.coalesce(pl.when(pl.col("identity") == "matched").then(pl.col(f"id_{c}")), pl.col(f"det_{c}")).alias(f"face_{c}")
          for c in ("x1", "y1", "x2", "y2")],
    ).drop([f"{p}_{c}" for p in ("id", "det") for c in ("x1", "y1", "x2", "y2")])
    exists = (lambda lp: bool(lp) and (config.PROJECT_ROOT / lp).exists()) if check_files else None
    df = apply_rules(df, exists)
    if df.filter(pl.col("usable") & ~pl.col("has_embedding")).height:
        log("note: %d usable pictures have no WD-EVA02 embedding", df.filter(pl.col("usable") & ~pl.col("has_embedding")).height)
    return df.sort("image_id")


def apply_rules(df: pl.DataFrame, file_exists=None, cap: int = SCREENSHOT_CAP, seed: int = SEED) -> pl.DataFrame:
    """The picture rules, in order: face-checked, solo (tags agree, one linked character, exactly one face), identity matched,
    screenshot cap, file on disk. Needs columns image_id, character_id, kind, local_path, tags_solo, tags_reason,
    n_linked_characters, n_faces, identity. Adds solo, capped, usable, reason (the first rule a picture fails; null when usable)."""
    df = df.with_columns(pl.col("n_faces").is_not_null().alias("face_checked"))
    solo = [solo_verdict(nf, tok, nl) for nf, tok, nl in df.select("n_faces", "tags_solo", "n_linked_characters").iter_rows()]
    df = df.with_columns(pl.Series("solo", solo, dtype=pl.Boolean))
    df = df.with_columns(((pl.col("solo") == True) & (pl.col("identity") == "matched")).fill_null(False).alias("eligible"))  # noqa: E712
    df = cap_screenshots(df, cap, seed)
    missing = set()
    if file_exists is not None:
        for iid, lp in df.filter(pl.col("eligible") & ~pl.col("capped")).select("image_id", "local_path").iter_rows():
            if not file_exists(lp):
                missing.add(iid)
    df = df.with_columns(pl.col("image_id").is_in(list(missing)).alias("file_missing"))
    reason = (
        pl.when(~pl.col("face_checked")).then(pl.lit("no face detection"))
        .when(pl.col("tags_solo") == False).then(pl.lit("not solo: ") + pl.col("tags_reason"))  # noqa: E712
        .when(pl.col("n_linked_characters") > 1).then(pl.lit("not solo: linked to ") + pl.col("n_linked_characters").cast(pl.Utf8) + pl.lit(" characters"))
        .when(pl.col("n_faces") != 1).then(pl.lit("not solo: ") + pl.col("n_faces").cast(pl.Utf8) + pl.lit(" faces"))
        .when(pl.col("identity").is_null()).then(pl.lit("identity not checked"))
        .when(pl.col("identity") != "matched").then(pl.lit("identity ") + pl.col("identity"))
        .when(pl.col("capped")).then(pl.lit(f"screenshot cap {SCREENSHOT_CAP}"))
        .when(pl.col("file_missing")).then(pl.lit("file missing"))
        .otherwise(None)
    )
    df = df.with_columns(reason.alias("reason")).with_columns(pl.col("reason").is_null().alias("usable"))
    return df.drop("eligible", "file_missing")


# ----------------------------------------------------------------------------- report and contact sheet


def summarise(img: pl.DataFrame, chars: pl.DataFrame) -> dict:
    TAGS_OK = (pl.col("tags_solo") != False).fill_null(True)  # noqa: E712, N806  (no tags: nothing disagrees)
    out: dict = {}
    by_src = []
    for (kind, src), g in sorted(img.group_by(["kind", "source"]), key=lambda kv: kv[0]):
        fcheck = g.filter(pl.col("face_checked"))
        solo = fcheck.filter(pl.col("solo"))
        ident = solo.filter(pl.col("identity") == "matched")
        chars_with = lambda d: d["character_id"].n_unique()  # noqa: E731
        by_src.append({
            "kind": kind, "source": src, "pictures": g.height, "characters": chars_with(g),
            "with_embedding": g.filter(pl.col("has_embedding")).height, "face_checked": fcheck.height, "face_checked_characters": chars_with(fcheck),
            "tags_not_solo_all": g.filter(pl.col("tags_solo") == False).height,  # noqa: E712
            "solo_rule_removes": fcheck.height - solo.height, "solo_rule_removes_characters": chars_with(fcheck) - chars_with(solo),
            "solo_removed_by_tags": fcheck.filter((pl.col("tags_solo") == False) & ~pl.col("tags_from_tagger")).height,  # noqa: E712
            "solo_removed_by_tagger": fcheck.filter((pl.col("tags_solo") == False) & pl.col("tags_from_tagger")).height,  # noqa: E712
            "solo_removed_by_link": fcheck.filter(TAGS_OK & (pl.col("n_linked_characters") > 1)).height,  # noqa: E712
            "solo_removed_by_faces_only": fcheck.filter(TAGS_OK & (pl.col("n_linked_characters") == 1) & (pl.col("n_faces") != 1)).height,  # noqa: E712
            "solo": solo.height, "solo_characters": chars_with(solo),
            "identity_removes": solo.height - ident.height, "identity_removes_characters": chars_with(solo) - chars_with(ident),
            "capped": g.filter(pl.col("capped")).height,
            "usable": g.filter(pl.col("usable")).height, "usable_characters": chars_with(g.filter(pl.col("usable"))),
            "usable_rating": {str(k): v for k, v in g.filter(pl.col("usable")).group_by("rating").len().iter_rows()},
            # pictures the rules cannot judge yet: never face-checked although the tags (where present) agree and one character is linked
            "unchecked_tags_agree": g.filter(~pl.col("face_checked") & TAGS_OK & (pl.col("n_linked_characters") == 1)).height,  # noqa: E712
            "unchecked_tags_agree_characters": chars_with(g.filter(~pl.col("face_checked") & TAGS_OK & (pl.col("n_linked_characters") == 1))),  # noqa: E712
            "unchecked_tags_agree_with_embedding": g.filter(~pl.col("face_checked") & TAGS_OK & (pl.col("n_linked_characters") == 1) & pl.col("has_embedding")).height,  # noqa: E712
        })
    out["by_source"] = by_src
    sc = img.filter((pl.col("kind") == "screenshot") & ~pl.col("face_checked") & (pl.col("tags_solo") == True) & (pl.col("n_linked_characters") == 1)  # noqa: E712
                    & (pl.col("n_faces_provider") == 1))
    per = sc.group_by("character_id").len()
    out["screenshots_unchecked_provider_one_face"] = {"pictures": sc.height, "characters": per.height,
                                                      "general_rated": sc.filter(pl.col("rating") == "g").height,
                                                      "after_cap": int(per["len"].clip(upper_bound=SCREENSHOT_CAP).sum()) if per.height else 0}
    out["reasons"] = {str(k): v for k, v in img.group_by("reason").len().sort("len", descending=True).iter_rows()}
    u = img.filter(pl.col("usable")).join(chars.select("character_id", "split"), on="character_id")
    out["usable_by_split"] = {s: {"pictures": g.height, "characters": g["character_id"].n_unique(),
                                  "by_kind": {k: v for k, v in g.group_by("kind").len().sort("kind").iter_rows()},
                                  "by_source": {k: v for k, v in g.group_by("source").len().sort("source").iter_rows()}}
                              for (s,), g in sorted(u.group_by("split"), key=lambda kv: kv[0])}
    out["characters_by_split"] = {s: n for s, n in chars.group_by("split").len().sort("split").iter_rows()}
    out["franchises_by_split"] = {s: n for s, n in chars.group_by("split").agg(pl.col("franchise").n_unique()).sort("split").iter_rows()}
    out["characters_without_usable_picture"] = chars.height - u["character_id"].n_unique()
    per_char = u.group_by("character_id").len()["len"]
    out["usable_pictures_per_character"] = {"median": float(per_char.median()), "p90": float(per_char.quantile(0.9)), "max": int(per_char.max())}
    gen = img.filter(pl.col("usable") & ((pl.col("rating") == "g") | pl.col("source").is_in(["mal", "anilist"])))
    out["stage2_general_rated_usable"] = {f"{k}/{s}": n for k, s, n in gen.group_by(["kind", "source"]).len().sort(["kind", "source"]).iter_rows()}
    return out


def contact_sheet(img: pl.DataFrame, chars: pl.DataFrame, path: Path, n: int = 200, cols: int = 20, cell: int = 128) -> None:
    from PIL import Image, ImageDraw

    pool = img.filter(pl.col("usable")).join(chars.select("character_id", "name", "split"), on="character_id").filter(pl.col("split") == "train")
    pick = pool.sample(n=min(n, pool.height), seed=SEED, shuffle=True)
    rows_n = (pick.height + cols - 1) // cols
    cap_h = 22
    sheet = Image.new("RGB", (cols * cell, rows_n * (cell + cap_h)), (250, 250, 250))
    draw = ImageDraw.Draw(sheet)
    for k, r in enumerate(pick.iter_rows(named=True)):
        x0, y0 = (k % cols) * cell, (k // cols) * (cell + cap_h)
        try:
            im = Image.open(config.PROJECT_ROOT / r["local_path"]).convert("RGB")
        except Exception:  # noqa: BLE001
            continue
        s = cell / max(im.size)
        th = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))))
        ox, oy = x0 + (cell - th.width) // 2, y0 + (cell - th.height) // 2
        sheet.paste(th, (ox, oy))
        if r["face_x1"] is not None:
            draw.rectangle([ox + r["face_x1"] * s, oy + r["face_y1"] * s, ox + r["face_x2"] * s, oy + r["face_y2"] * s], outline=(220, 30, 30), width=2)
        draw.text((x0 + 2, y0 + cell + 1), (r["name"] or "")[:20], fill=(20, 20, 20))
        draw.text((x0 + 2, y0 + cell + 11), f"{r['source']} {r['kind'][:8]}", fill=(90, 90, 90))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=85)


# ----------------------------------------------------------------------------- main


def build(contact: bool = True, check_files: bool = True, use_features: bool = True) -> dict:
    t0 = time.time()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    OUT_REPO.mkdir(parents=True, exist_ok=True)
    res = _ro(config.RESULTS_DB)
    log("labels")
    labels, lab_info = build_labels(res)
    log("characters and splits")
    chars, splits, split_info = build_characters(res)
    res.close()
    log("pictures")
    img = build_images(config.DB_PATH, set(chars["character_id"].to_list()), check_files=check_files, use_features=use_features)
    img = img.join(chars.select("character_id", "split"), on="character_id", how="left")
    usable_n = img.filter(pl.col("usable")).group_by("character_id").agg(
        pl.len().alias("usable_pictures"),
        (pl.col("kind") == "official_art").sum().alias("usable_official_art"),
        (pl.col("kind") == "screenshot").sum().alias("usable_screenshots"),
        (pl.col("kind") == "fan_art").sum().alias("usable_fan_art"))
    chars = chars.join(usable_n, on="character_id", how="left").with_columns(
        pl.col(c).fill_null(0).cast(pl.Int64) for c in ("usable_pictures", "usable_official_art", "usable_screenshots", "usable_fan_art")).sort("character_id")
    fr_n = chars.group_by("franchise").agg(pl.len().alias("n_characters"), pl.col("usable_pictures").sum().alias("n_usable_pictures"))
    splits = splits.join(fr_n, on="franchise", how="left").sort(["split", "franchise"])
    # invariants
    per_fr = chars.group_by("franchise").agg(pl.col("split").n_unique().alias("n"))
    assert per_fr["n"].max() == 1, "a franchise sits in two splits"
    assert chars["character_id"].n_unique() == chars.height
    u = img.filter(pl.col("usable"))
    assert (u["n_faces"] == 1).all() and (u["identity"] == "matched").all() and (u["n_linked_characters"] == 1).all()
    assert u.filter(pl.col("tags_solo") == False).height == 0  # noqa: E712
    assert (u.filter(pl.col("kind") == "screenshot").group_by("character_id").len()["len"].max() or 0) <= SCREENSHOT_CAP
    log("writing")
    chars.write_parquet(OUT_REPO / "characters.parquet", compression="zstd")
    labels.write_parquet(OUT_REPO / "labels.parquet", compression="zstd")
    splits.write_parquet(OUT_REPO / "splits.parquet", compression="zstd")
    img.write_parquet(OUT_LOCAL / "images.parquet", compression="zstd")
    summary = {"version": VERSION, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": SEED, "screenshot_cap": SCREENSHOT_CAP,
               "validation_share": VAL_SHARE, "characters": chars.height, "labels": lab_info, "splits": split_info,
               **summarise(img, chars),
               "files": {p.name: p.stat().st_size for p in (OUT_REPO / "characters.parquet", OUT_REPO / "labels.parquet", OUT_REPO / "splits.parquet",
                                                             OUT_LOCAL / "images.parquet")}}
    (OUT_LOCAL / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    if contact:
        log("contact sheet")
        contact_sheet(img, chars, OUT_LOCAL / "contact_train.jpg")
    log("done in %.0f s: %d characters, %d pictures, %d usable", time.time() - t0, chars.height, img.height, u.height)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-contact", action="store_true", help="skip the contact sheet")
    ap.add_argument("--no-file-check", action="store_true", help="do not check that usable pictures exist on disk")
    ap.add_argument("--no-features", action="store_true", help="ignore the checks added by dataset/features.py (data/dataset/features/)")
    a = ap.parse_args()
    s = build(contact=not a.no_contact, check_files=not a.no_file_check, use_features=not a.no_features)
    print(json.dumps({k: s[k] for k in ("characters_by_split", "franchises_by_split", "usable_by_split")}, indent=1))


if __name__ == "__main__":
    main()
