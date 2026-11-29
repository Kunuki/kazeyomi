"""Training set for the childlike-design image model (reviewer, 2026-11-11: "train a model on Danbooru tags; only one character per
image; the tags may be gender-biased, so a second model for shotas").

Labels come from the tags of each POST, not from the character, so the model learns how the fandom labels bodies and faces:
  childlike  child, aged_down, randoseru, kindergarten_uniform; plus solo posts of a character whose numeric age is <= 12
  petite     petite, flat_chest (female posts; a weaker, body-only signal, kept as a second target)
  adult      mature_female, old_woman, old_man, large_breasts, huge_breasts, muscular(_male/_female), curvy, tall_female, tall_male;
             plus solo posts of a character whose numeric age is >= 20 and that carry no childlike tag
Every image must be `solo` with at most one character tag, rated general (the only rating this project downloads), and not
no_humans / animal_focus / furry / chibi / comic / monochrome / greyscale / cosplay / genderswap. Female (1girl) and male (1boy)
posts are kept apart: 63_design_model.py trains one model per presentation. Danbooru's own loli / shota tags are not visible to
the anonymous API, so they cannot be labels.

Steps (each resumable):
  --fetch    polite by-tag fetch of extra posts where the local corpus is thin (male positives ~600 locally): two-tag searches
             (the anonymous limit), 200 posts per page, general rating, downloaded to data/raw/danbooru_tagset/<query>/.
             Index: data/scratch/dere/design_set/fetched.parquet
  --select   the training list from the local corpus (per-character cap so no character dominates) plus the fetched posts:
             data/scratch/dere/design_set/train_list.parquet (image key, path, gender, labels, origin)
  --embed    WD-EVA02 pre-logits for every listed image that the wd_eva02_mps store does not already hold (same model, same
             preprocessing as 20_embed_images.py), into data/scratch/dere/emb/design_set/ (emb_XXXX.npy + index_XXXX.parquet)
usage: uv run python pipeline/62_design_set.py --fetch [--per-query 2500] | --select | --embed
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from kazeyomi import config, db, http  # noqa: E402

OUT = C.OUT / "design_set"
RAW = config.RAW_DIR / "danbooru_tagset"
SOURCE = "danbooru"
QUERIES = ["child 1boy", "aged_down 1boy", "child 1girl", "petite 1girl",
           # 2026-11-26: busty child-like designs (oppai loli); the set had 7 such posts, so the model could not learn that a large chest
           # does not make a design adult (Komaro Michinoku, 131 cm: 0.5%). 257 general-rated posts exist
           "oppai_loli rating:g"]  # two tags each: the anonymous search limit
CHILD = {"child", "aged_down", "randoseru", "kindergarten_uniform", "oppai_loli"}
PETITE = {"petite", "flat_chest"}
ADULT = {"mature_female", "old_woman", "old_man", "large_breasts", "huge_breasts", "muscular", "muscular_male", "muscular_female", "curvy", "tall_female", "tall_male"}
EXCLUDE = {"no_humans", "animal_focus", "furry", "chibi", "comic", "monochrome", "greyscale", "cosplay", "genderswap", "multiple_girls", "multiple_boys", "2girls", "2boys", "3girls", "3boys"}


def usable(general: set[str], n_char: int) -> str | None:
    """'female' / 'male' when the post is a usable single-character picture, else None."""
    if "solo" not in general or n_char > 1 or general & EXCLUDE:
        return None
    g, b = "1girl" in general, "1boy" in general
    if g == b:
        return None
    return "female" if g else "male"


def labels(general: set[str], age: float | None) -> dict:
    child = bool(general & CHILD) or (age is not None and age <= 12)
    petite = bool(general & PETITE)
    adult = (bool(general & ADULT) or (age is not None and age >= 20)) and not child
    return {"child": child, "petite": petite, "adult": adult}


def fetch(per_query: int, only: str | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    done = pl.read_parquet(OUT / "fetched.parquet") if (OUT / "fetched.parquet").exists() else None
    have = set(done["post_id"].to_list()) if done is not None else set()
    rows = done.to_dicts() if done is not None else []
    for r in rows:  # older rows: their copyright lives in loli_v3/fetched_copyright.json
        r.setdefault("copyright", "")
    for q in QUERIES:
        if only and q != only:
            continue
        n_q = sum(1 for r in rows if r["query"] == q)
        page = 1
        while n_q < per_query and page <= 50:
            posts = http.get(f"{config.DANBOORU_URL}/posts.json", source=SOURCE, params={"tags": q, "limit": 200, "page": page})
            posts = posts.json() if posts.status == 200 and posts.text else []
            if not posts:
                break
            for p in posts:
                if n_q >= per_query:
                    break
                if p["id"] in have or p.get("rating") != "g" or p.get("file_ext") not in {"jpg", "png", "webp"} or not p.get("large_file_url"):
                    continue
                general = set((p.get("tag_string_general") or "").split())
                n_char = len((p.get("tag_string_character") or "").split())
                gender = usable(general, n_char)
                if gender is None:
                    continue
                url = p["large_file_url"]
                ext = url.rsplit(".", 1)[-1].split("?")[0]
                dest = RAW / q.replace(" ", "_") / f"danbooru_{p['id']}.{ext}"
                if not http.download(url, dest, source=SOURCE):
                    continue
                rows.append({"post_id": int(p["id"]), "query": q, "path": str(dest.relative_to(config.PROJECT_ROOT)), "gender": gender,
                             "general": " ".join(sorted(general)), "n_char": n_char, "copyright": p.get("tag_string_copyright") or "", "width": p.get("image_width"), "height": p.get("image_height")})
                have.add(p["id"]); n_q += 1
            page += 1
            pl.DataFrame(rows).write_parquet(OUT / "fetched.parquet")
        C.log("fetch %r: %d posts kept (general rating, solo, single character)", q, n_q)
    C.log("fetched set: %d posts", len(rows))


SAFEBOORU = [("loli solo 1girl", "female"), ("shota solo 1boy", "male")]


def fetch_safebooru(per_query: int = 1000) -> None:
    """Safebooru's 'loli' / 'shota' tags on safe-rated (rating 's') solo images: the boorus use these tags for content, not design
    (Danbooru: 215,792 'loli' posts, 2 of them rated general; Safebooru's sample post was rated questionable), so only the explicitly
    safe-rated subset is taken (about 320 girls / 70 boys) and it serves as a check of the design model, not as training data."""
    import re
    OUT.mkdir(parents=True, exist_ok=True)
    rows = pl.read_parquet(OUT / "safebooru.parquet").to_dicts() if (OUT / "safebooru.parquet").exists() else []
    have = {r["post_id"] for r in rows}
    for q, gender in SAFEBOORU:
        n_q = sum(1 for r in rows if r["query"] == q); pid = 0
        while n_q < per_query and pid < 20:
            resp = http.get("https://safebooru.org/index.php", source="safebooru", params={"page": "dapi", "s": "post", "q": "index", "tags": q, "limit": 100, "pid": pid})
            posts = re.findall(r"<post ([^>]+)/?>", resp.text or "") if resp.status == 200 else []
            if not posts:
                break
            for raw in posts:
                a = dict(re.findall(r'(\w+)="([^"]*)"', raw))
                if a.get("rating") != "s" or int(a.get("id", 0)) in have or not a.get("file_url"):
                    continue
                general = set((a.get("tags") or "").split())
                if general & EXCLUDE or "solo" not in general:
                    continue
                ext = a["file_url"].rsplit(".", 1)[-1].split("?")[0].lower()
                if ext not in {"jpg", "jpeg", "png", "webp"}:
                    continue
                dest = config.RAW_DIR / "safebooru_tagset" / q.replace(" ", "_") / f"safebooru_{a['id']}.{ext}"
                if not http.download(a["file_url"], dest, source="safebooru"):
                    continue
                rows.append({"post_id": int(a["id"]), "query": q, "path": str(dest.relative_to(config.PROJECT_ROOT)), "gender": gender, "general": " ".join(sorted(general)), "rating": "s"})
                have.add(int(a["id"])); n_q += 1
            pid += 1
            pl.DataFrame(rows).write_parquet(OUT / "safebooru.parquet")
        C.log("safebooru %r: %d safe-rated solo posts kept", q, n_q)


def select() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = C.ensure_exp_db()
    age = {cid: json.loads(pj)["extra"].get("age") for cid, pj in con.execute("SELECT character_id, payload_json FROM result WHERE experiment='loli_profile'")}
    con.close()
    rows = []
    for r in db.all_rows("SELECT image_id, character_id, local_path, tags_json FROM image WHERE source='danbooru' AND tags_json IS NOT NULL AND local_path IS NOT NULL"):
        tj = json.loads(r["tags_json"]); general = set((tj.get("general") or "").split()); n_char = len((tj.get("character") or "").split())
        gender = usable(general, n_char)
        if gender is None:
            continue
        lab = labels(general, age.get(r["character_id"]))
        if not (lab["child"] or lab["petite"] or lab["adult"]):
            continue
        rows.append({"key": f"db:{r['image_id']}", "image_id": r["image_id"], "character_id": r["character_id"], "path": r["local_path"], "gender": gender, "origin": "corpus", **lab})
    df = pl.DataFrame(rows)
    # per-character cap: positives 6, adults 4 (12,000 large_breasts posts would otherwise be a handful of characters)
    df = df.with_columns(pl.int_range(pl.len()).shuffle(seed=0).over("character_id").alias("n"))
    df = df.filter(((pl.col("child") | pl.col("petite")) & (pl.col("n") < 6)) | (pl.col("adult") & (pl.col("n") < 4))).drop("n")
    if (OUT / "fetched.parquet").exists():
        f = pl.read_parquet(OUT / "fetched.parquet")
        frows = []
        for r in f.to_dicts():
            lab = labels(set(r["general"].split()), None)
            frows.append({"key": f"tag:{r['post_id']}", "image_id": None, "character_id": None, "path": r["path"], "gender": r["gender"], "origin": "fetched", **lab})
        df = pl.concat([df, pl.DataFrame(frows, schema_overrides={"image_id": pl.Int64, "character_id": pl.Int64})], how="diagonal_relaxed")
    if (OUT / "safebooru.parquet").exists():  # validation only: 63 keeps origin 'safebooru' out of training
        sb = pl.read_parquet(OUT / "safebooru.parquet")
        srows = [{"key": f"sb:{r['post_id']}", "image_id": None, "character_id": None, "path": r["path"], "gender": r["gender"], "origin": "safebooru", "child": False, "petite": False, "adult": False} for r in sb.to_dicts()]
        if srows:
            df = pl.concat([df, pl.DataFrame(srows, schema_overrides={"image_id": pl.Int64, "character_id": pl.Int64})], how="diagonal_relaxed")
    df.write_parquet(OUT / "train_list.parquet")
    for g in ("female", "male"):
        d = df.filter(pl.col("gender") == g)
        C.log("%s: %d images; child %d, petite %d, adult %d (%d fetched)", g, d.height, int(d["child"].sum()), int(d["petite"].sum()), int(d["adult"].sum()), int((d["origin"] == "fetched").sum()))


def embed(batch: int = 16) -> None:
    import imgfeat as F
    import timm
    import torch
    from PIL import Image

    lst = pl.read_parquet(OUT / "train_list.parquet")
    have_store = set(F.index("wd_eva02_mps")["image_id"].to_list())
    out = C.OUT / "emb" / "design_set"
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    shard_no = 0
    for p in sorted(out.glob("index_*.parquet")):
        done.update(pl.read_parquet(p)["key"].to_list()); shard_no = int(p.stem.split("_")[1]) + 1
    in_store = pl.col("image_id").is_in(list(have_store)).fill_null(False)  # fetched posts have no image_id: null would drop them from the todo list
    todo = lst.filter(~pl.col("key").is_in(list(done))).filter(~in_store)
    C.log("design set: %d images listed, %d already in the wd_eva02 store, %d embedded earlier, %d to do", lst.height, int(lst["image_id"].is_in(list(have_store)).fill_null(False).sum()), len(done), todo.height)
    if not todo.height:
        return
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = timm.create_model("hf-hub:SmilingWolf/wd-eva02-large-tagger-v3", pretrained=True).eval().to(dev)
    size = net.pretrained_cfg.get("input_size", (3, 448, 448))[-1]
    torch.set_num_threads(2)

    def prep(path: Path) -> torch.Tensor:  # identical to 20_embed_images.py
        im = Image.open(path).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
        s = max(im.size)
        sq = Image.new("RGB", (s, s), (255, 255, 255))
        sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
        arr = np.asarray(sq.resize((size, size), Image.BICUBIC), dtype=np.float32)[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray((arr - 127.5) / 127.5)).permute(2, 0, 1)

    buf_keys, buf_emb, t0, n = [], [], time.time(), 0
    rows = todo.to_dicts()

    def flush():
        nonlocal shard_no, buf_keys, buf_emb
        if not buf_keys:
            return
        np.save(out / f"emb_{shard_no:04d}.npy", np.stack(buf_emb))
        pl.DataFrame({"key": buf_keys, "shard": [shard_no] * len(buf_keys), "row": list(range(len(buf_keys)))}).write_parquet(out / f"index_{shard_no:04d}.parquet")
        shard_no += 1; buf_keys, buf_emb = [], []

    for s in range(0, len(rows), batch):
        chunk = rows[s: s + batch]
        tensors, keys = [], []
        for r in chunk:
            try:
                tensors.append(prep(config.PROJECT_ROOT / r["path"])); keys.append(r["key"])
            except Exception as e:  # unreadable file
                C.log("fail %s: %s", r["key"], str(e)[:100])
        if tensors:
            with torch.no_grad():
                f = net.forward_head(net.forward_features(torch.stack(tensors).to(dev)), pre_logits=True).float().cpu().numpy()
            buf_keys += keys; buf_emb += [e.astype(np.float16) for e in f]
        n += len(chunk)
        if len(buf_keys) >= 2048:
            flush()
        if (s // batch) % 50 == 0:
            rate = n / max(time.time() - t0, 1e-6)
            C.log("embedded %d/%d (%.1f img/s, ~%.1f h left)", n, len(rows), rate, (len(rows) - n) / max(rate, 1e-6) / 3600)
    flush()
    C.log("design-set embeddings done: %d images in %.0f min", n, (time.time() - t0) / 60)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true"); ap.add_argument("--select", action="store_true"); ap.add_argument("--embed", action="store_true")
    ap.add_argument("--fetch-safebooru", action="store_true", help="safe-rated Safebooru posts tagged loli / shota, as a validation set")
    ap.add_argument("--per-query", type=int, default=2500)
    ap.add_argument("--only", default=None, help="fetch only this query (the others are complete)")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    if a.fetch:
        fetch(a.per_query, a.only)
    if a.fetch_safebooru:
        fetch_safebooru()
    if a.select:
        select()
    if a.embed:
        embed(a.batch)


if __name__ == "__main__":
    main()
