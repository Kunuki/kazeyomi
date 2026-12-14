"""Art style pillar, round three, step 1: cut the characters' faces out of the pilot frames.

How characters are drawn is what the style clusters must follow, so the style vector is built from faces alone:
  - every non-credit pilot screenshot goes through the anime face detector (imgutils detect_faces);
  - up to three faces per frame are kept (at least 48 px high, confidence 0.5 or more);
  - each face is cut out as a square 1.5 times the face box (so it holds the chin, ears and hairline but little else) and
    stored twice at 224 px: in colour (for the reviewer) and in grey (for the models: no palette, no hair or eye colour);
  - on each crop the eye detector gives eye height and width relative to the face (how large the eyes are drawn);
  - on frames with a face the person detector gives body height over face height when the whole figure is in the frame
    (how many heads tall the characters are drawn).
Resumable: frames already done are skipped.

Output: data/experiments/art_style/faces/{faces.parquet, done.parquet, colour/<id>.jpg, grey/<id>.jpg}
        and the picture sets faces_grey_pictures.parquet / faces_colour_pictures.parquet for embed.py
With --full the same is done for every other anime with screenshots (up to --per-show face frames each, faces only, no eye
or body measurements) into faces_full/ and the picture sets facesfull_{grey,colour}: the material for learning the distance.

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/faces.py [--full --per-show 30]
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import polars as pl  # noqa: E402
from PIL import Image  # noqa: E402

import embed as EM  # noqa: E402
import meta_common as M  # noqa: E402

OUT = EM.OUT / "faces"
MAX_FACES = 3
MIN_HEIGHT = 48
EXPAND = 1.5
SIZE = 224
SCHEMA = {"face_id": pl.Utf8, "pic_id": pl.Utf8, "anime_id": pl.Int64, "episode_id": pl.Int64, "split": pl.Utf8, "year": pl.Int64,
          "conf": pl.Float32, "face_h": pl.Float32, "frame_h": pl.Float32, "eyes": pl.Int64, "eye_h": pl.Float32, "eye_w": pl.Float32,
          "body_faces": pl.Float32}


def square(box: tuple, w: int, h: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    side = min(EXPAND * max(x1 - x0, y1 - y0), w, h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.05 * (y1 - y0)
    left = min(max(cx - side / 2, 0), w - side)
    top = min(max(cy - side / 2, 0), h - side)
    return int(left), int(top), int(left + side), int(top + side)


def one(row: dict) -> list[dict]:
    from imgutils.detect import detect_eyes, detect_faces, detect_person
    try:
        im = Image.open(M.ROOT / row["local_path"]).convert("RGB")
    except OSError:
        return []
    w, h = im.size
    found = [f for f in detect_faces(im) if f[2] >= 0.5 and f[0][3] - f[0][1] >= MIN_HEIGHT]
    found = sorted(found, key=lambda f: -(f[0][3] - f[0][1]))[:MAX_FACES]
    if not found:
        return []
    light, dest = row.get("light", False), row.get("out", OUT)
    people = [] if light else [p[0] for p in detect_person(im) if p[2] >= 0.5]
    out = []
    for k, (box, _, conf) in enumerate(found):
        fh, fw = box[3] - box[1], box[2] - box[0]
        crop = im.crop(square(box, w, h)).resize((SIZE, SIZE), Image.LANCZOS)
        face_id = f"{row['pic_id']}_{k}"
        crop.save(dest / "colour" / f"{face_id}.jpg", quality=88)
        crop.convert("L").convert("RGB").save(dest / "grey" / f"{face_id}.jpg", quality=88)
        tight = im.crop((max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])))
        eyes = [] if light else [e[0] for e in detect_eyes(tight) if e[2] >= 0.4][:2]
        eye_h = sum(e[3] - e[1] for e in eyes) / len(eyes) / fh if eyes else None
        eye_w = sum(e[2] - e[0] for e in eyes) / len(eyes) / fw if eyes else None
        body = None
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        for p in people:  # the whole figure is in the frame when its box stays clear of the top and bottom edges
            if p[0] <= cx <= p[2] and p[1] <= cy <= p[3] and p[1] > 0.02 * h and p[3] < 0.98 * h and (p[3] - p[1]) > 2.5 * fh:
                body = (p[3] - p[1]) / fh
                break
        out.append({"face_id": face_id, "pic_id": row["pic_id"], "anime_id": row["anime_id"], "episode_id": row["episode_id"], "split": row["split"],
                    "year": row["year"], "conf": conf, "face_h": fh, "frame_h": float(h), "eyes": len(eyes), "eye_h": eye_h, "eye_w": eye_w, "body_faces": body})
    return out


def frames_full(per_show: int) -> pl.DataFrame:
    """Every anime with uniform screenshots that is not in the pilot: up to `per_show` general-rated frames the source flags as
    having a face, spread over its episodes."""
    main = M.main_ro()
    split = pl.read_parquet(M.SPLIT)
    pilot = set(pl.read_parquet(EM.OUT / "show_style" / "frames.parquet")["anime_id"].unique().to_list())
    info = {r[0]: r[1] for r in split.select("anime_id", "split").iter_rows()}
    year = {r["anime_id"]: r["year"] for r in main.execute("SELECT anime_id, year FROM anime")}
    rows = []
    by: dict[int, list] = {}
    for aid, fid, ep, lp in main.execute(
            "SELECT fa.anime_id, fi.id, fi.episode_id, fi.local_path FROM fancaps_image fi JOIN fancaps_anime fa USING(bangumi_id) "
            "WHERE fi.reason IN ('sample','both') AND fi.rating='general' AND fi.status='done' AND fi.has_face=1 AND fa.anime_id IS NOT NULL "
            "ORDER BY fa.anime_id, fi.episode_id, fi.id"):
        if aid not in pilot and aid in info:
            by.setdefault(aid, []).append((fid, ep, lp))
    for aid, items in by.items():
        step = max(1, len(items) // per_show)
        for fid, ep, lp in items[step // 2::step][:per_show]:
            rows.append({"pic_id": f"s{fid}", "anime_id": aid, "episode_id": ep, "split": info[aid], "year": year.get(aid), "local_path": lp})
    return pl.DataFrame(rows)


def main(full: bool = False, per_show: int = 30) -> None:
    out = EM.OUT / "faces_full" if full else OUT
    name = "facesfull" if full else "faces"
    for sub in ("colour", "grey"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    frames = frames_full(per_show) if full else pl.read_parquet(EM.OUT / "show_style" / "frames.parquet").filter(~pl.col("credit"))
    done_file, faces_file = out / "done.parquet", out / "faces.parquet"
    done = set(pl.read_parquet(done_file)["pic_id"].to_list()) if done_file.exists() else set()
    rows = [{**r, "light": full, "out": out} for r in frames.select("pic_id", "anime_id", "episode_id", "split", "year", "local_path").iter_rows(named=True) if r["pic_id"] not in done]
    faces = pl.read_parquet(faces_file).to_dicts() if faces_file.exists() else []
    M.log("%s: %d frames of %d shows to do (%d done, %d faces so far)", name, len(rows), frames["anime_id"].n_unique(), len(done), len(faces))
    t0 = time.time()

    def save() -> None:
        pl.DataFrame(faces, schema=SCHEMA).write_parquet(faces_file)
        pl.DataFrame({"pic_id": sorted(done)}).write_parquet(done_file)

    with ThreadPoolExecutor(6) as ex:
        for k in range(0, len(rows), 240):
            part = rows[k:k + 240]
            for r, found in zip(part, ex.map(one, part)):
                faces += found
                done.add(r["pic_id"])
            if (k // 240) % 10 == 0:
                save()
                rate = (k + len(part)) / (time.time() - t0)
                M.log("  %d / %d frames, %d faces (%.1f frames/s, ~%.0f min left)", k + len(part), len(rows), len(faces), rate, (len(rows) - k - len(part)) / rate / 60)
    save()
    df = pl.DataFrame(faces, schema=SCHEMA)
    for kind in ("grey", "colour"):
        df.select(pl.col("face_id").alias("pic_id"), "anime_id", "split", "year", "episode_id",
                  pl.format("data/experiments/art_style/{}/{}/{}.jpg", pl.lit(out.name), pl.lit(kind), pl.col("face_id")).alias("local_path"),
                  pl.lit("face").alias("view")).write_parquet(EM.OUT / f"{name}_{kind}_pictures.parquet")
    per = df.group_by("anime_id").len()["len"]
    M.log("%s done: %d faces from %d frames of %d shows; per show min %d, median %d", name, len(df), df["pic_id"].n_unique(), len(per), per.min(), per.median())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="every other anime with screenshots (faces only: no eye or body measurements)")
    ap.add_argument("--per-show", type=int, default=30)
    a = ap.parse_args()
    main(a.full, a.per_show)
