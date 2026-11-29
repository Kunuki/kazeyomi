"""Segmented image features: face, eyes, mouth, hair (head minus face), upper body and the whole image, each embedded separately.

For every official-art image that already has a whole-image WD embedding (imgfeat index), anime detectors from
dghs-imgutils find the largest face, its eyes, the head and the half body; the mouth is the lower part of the face box
(no anime mouth detector exists). Every crop goes through one fixed encoder (DINOv2 ViT-S/14 at 224 px, timm, frozen
weights) so parts live in a common 384-d space and can be clustered and probed separately, then merged.

Resumable: shards of --shard images under data/scratch/dere/parts/ as emb_NNNN.npy (n x P x 384 float16, NaN where a part
was not found) + index_NNNN.parquet (image_id, character_id, shard, row, boxes as JSON). Log: "HH:MM:SS parts N/M".

usage: nohup uv run python -u pipeline/23_parts.py [--limit N] [--shard 2000] > data/logs/parts.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import imgfeat as F  # noqa: E402
from kazeyomi import config, db  # noqa: E402

PARTS = ["whole", "face", "eyes", "mouth", "hair", "body"]
OUT = C.OUT / "parts"
ENCODER = "vit_small_patch14_dinov2.lvd142m"


def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inside(pt, b):
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


def _expand(b, f, W, H):
    w, h = b[2] - b[0], b[3] - b[1]
    return (max(0, int(b[0] - f * w)), max(0, int(b[1] - f * h)), min(W, int(b[2] + f * w)), min(H, int(b[3] + f * h)))


def detect_parts(im) -> dict:
    """Boxes per part for the dominant (largest, most confident) face; None where not found."""
    from imgutils.detect import detect_eyes, detect_faces, detect_halfbody, detect_heads

    W, H = im.size
    faces = detect_faces(im)
    out: dict = {"n_faces": len(faces)}
    if not faces:
        return out
    fb, _, fc = max(faces, key=lambda t: _area(t[0]) * t[2])
    out["face"] = _expand(fb, 0.08, W, H)
    out["face_conf"] = round(float(fc), 3)
    out["face_share"] = round(_area(fb) / max(1, W * H), 4)  # small share = group picture / crowd; filtered at aggregation
    cx, cy = (fb[0] + fb[2]) / 2, (fb[1] + fb[3]) / 2
    eyes = [e for e, _, _ in detect_eyes(im) if _inside(((e[0] + e[2]) / 2, (e[1] + e[3]) / 2), fb)]
    eyes = sorted(eyes, key=_area, reverse=True)[:2]
    out["eyes"] = [_expand(e, 0.35, W, H) for e in eyes] or None
    fw, fh = fb[2] - fb[0], fb[3] - fb[1]
    out["mouth"] = (int(fb[0] + 0.2 * fw), int(fb[1] + 0.6 * fh), int(fb[2] - 0.2 * fw), min(H, int(fb[3] + 0.02 * fh)))
    heads = [h for h, _, _ in detect_heads(im) if _inside((cx, cy), h)]
    out["hair"] = _expand(max(heads, key=_area), 0.05, W, H) if heads else None
    bodies = [b for b, _, _ in detect_halfbody(im) if _inside((cx, cy), b)]
    out["body"] = max(bodies, key=_area) if bodies else None
    return out


def crops(im, boxes: dict) -> dict:
    """PIL crops per part (list for eyes). The hair crop is the head with the face region filled by its mean colour."""
    from PIL import Image

    out = {"whole": im}
    if boxes.get("face"):
        out["face"] = im.crop(boxes["face"])
        out["mouth"] = im.crop(boxes["mouth"])
    if boxes.get("eyes"):
        out["eyes"] = [im.crop(e) for e in boxes["eyes"]]
    if boxes.get("hair"):
        head = im.crop(boxes["hair"]).copy()
        f = boxes["face"]
        hx, hy = boxes["hair"][0], boxes["hair"][1]
        fx1, fy1, fx2, fy2 = f[0] - hx, f[1] - hy, f[2] - hx, f[3] - hy
        # keep the forehead/bangs: mask only the lower 70% of the face box
        fy1 = int(fy1 + 0.3 * (fy2 - fy1))
        region = head.crop((max(0, fx1), max(0, fy1), max(0, fx2), max(0, fy2)))
        if region.size[0] > 0 and region.size[1] > 0:
            mean = tuple(int(v) for v in np.asarray(region).reshape(-1, 3).mean(0))
            head.paste(Image.new("RGB", region.size, mean), (max(0, fx1), max(0, fy1)))
        out["hair"] = head
    if boxes.get("body"):
        out["body"] = im.crop(boxes["body"])
    return out


class Encoder:
    def __init__(self):
        import timm
        import torch

        self.torch = torch
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = timm.create_model(ENCODER, pretrained=True, num_classes=0, img_size=224).eval().to(self.dev)
        cfg = timm.data.resolve_data_config({}, model=self.model)
        self.mean = np.array(cfg["mean"], dtype=np.float32)[:, None, None]
        self.std = np.array(cfg["std"], dtype=np.float32)[:, None, None]

    def __call__(self, ims: list) -> np.ndarray:
        if not ims:
            return np.zeros((0, 384), dtype=np.float32)
        arr = []
        for im in ims:
            im = im.convert("RGB")
            # pad to square (keeps aspect ratio of eyes/mouth), then 224
            w, h = im.size
            s = max(w, h, 1)
            from PIL import Image

            canvas = Image.new("RGB", (s, s), tuple(int(v) for v in np.asarray(im).reshape(-1, 3).mean(0)) if w * h else (128, 128, 128))
            canvas.paste(im, ((s - w) // 2, (s - h) // 2))
            x = np.asarray(canvas.resize((224, 224), Image.BICUBIC), dtype=np.float32).transpose(2, 0, 1) / 255.0
            arr.append((x - self.mean) / self.std)
        out = []
        with self.torch.no_grad():
            for s in range(0, len(arr), 128):
                x = self.torch.from_numpy(np.stack(arr[s : s + 128])).to(self.dev)
                y = self.model(x)
                out.append(y.float().cpu().numpy())
        E = np.vstack(out)
        return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="max images (for a smoke test)")
    ap.add_argument("--shard", type=int, default=2000)
    ap.add_argument("--kind", default="official_art")
    ap.add_argument("--focus-only", action="store_true", help="only characters of the focus shows (focus_shows.json)")
    ap.add_argument("--per-char", type=int, default=None, help="images per character: the portrait first, then official art by score")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    idx = F.index("wd_eva02_mps").filter(pl.col("kind") == a.kind)
    rank = {c: i for i, c in enumerate(C.load_json("char_ids"))}
    if a.focus_only:
        keep = set(C.focus_characters())
        rank = {c: i for c, i in rank.items() if c in keep}
    idx = idx.filter(pl.col("character_id").is_in(list(rank))).with_columns(pl.col("character_id").replace_strict(rank, default=10**9).alias("r"))
    # order within a character: the AniList/MAL portrait first (identity anchor for 25_parts_ccip.py), then by Danbooru score
    meta = []
    for chunk in C._chunks(idx["image_id"].to_list()):
        q = ",".join("?" * len(chunk))
        meta += [(r["image_id"], r["source"], r["score"] or 0) for r in db.all_rows(f"SELECT image_id, source, score FROM image WHERE image_id IN ({q})", tuple(chunk))]
    mdf = pl.DataFrame(meta, schema=["image_id", "src", "score"], orient="row").with_columns(pl.col("src").is_in(["anilist", "mal"]).cast(pl.Int8).alias("portrait"))
    idx = idx.join(mdf, on="image_id", how="left").with_columns(pl.col("portrait").fill_null(0), pl.col("score").fill_null(0)).sort(["r", "portrait", "score", "image_id"], descending=[False, True, True, False])
    if a.per_char:
        idx = idx.with_columns(pl.col("image_id").cum_count().over("character_id").alias("nth")).filter(pl.col("nth") <= a.per_char).drop("nth")
    idx = idx.drop(["src", "score", "portrait"])
    done: set[int] = set()
    shards = sorted(OUT.glob("index_*.parquet"))
    for p in shards:
        done.update(pl.read_parquet(p)["image_id"].to_list())
    todo = [i for i in idx["image_id"].to_list() if i not in done]
    if a.limit:
        todo = todo[: a.limit]
    total = len(done) + len(todo)
    C.log("parts: %d images done, %d to do (%s, encoder %s)", len(done), len(todo), a.kind, ENCODER)
    paths: dict[int, str] = {}
    chars: dict[int, int] = {}
    for chunk in C._chunks(todo):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT image_id, character_id, local_path FROM image WHERE image_id IN ({q})", tuple(chunk)):
            paths[r["image_id"]] = r["local_path"]
            chars[r["image_id"]] = r["character_id"]
    enc = Encoder()
    from PIL import Image

    shard_no = len(shards)
    n_done = len(done)
    for s in range(0, len(todo), a.shard):
        ids = todo[s : s + a.shard]
        E = np.full((len(ids), len(PARTS), 384), np.nan, dtype=np.float16)
        rows = []
        pending: list[tuple[int, int, list]] = []  # (row, part, crops)
        for row, iid in enumerate(ids):
            p = paths.get(iid)
            try:
                im = Image.open(config.PROJECT_ROOT / p).convert("RGB") if p else None
            except Exception:  # unreadable file
                im = None
            boxes = detect_parts(im) if im is not None else {"n_faces": 0}
            rows.append({"image_id": iid, "character_id": chars.get(iid), "shard": shard_no, "row": row, "boxes": json.dumps(boxes)})
            if im is None:
                continue
            for part, cr in crops(im, boxes).items():
                pending.append((row, PARTS.index(part), cr if isinstance(cr, list) else [cr]))
            if len(pending) >= 512 or row == len(ids) - 1:
                flat = [c for _, _, cs in pending for c in cs]
                emb = enc(flat)
                k = 0
                for r_, p_, cs in pending:
                    E[r_, p_] = emb[k : k + len(cs)].mean(0).astype(np.float16)
                    k += len(cs)
                pending = []
            n_done += 1
            if n_done % 200 == 0:
                C.log("parts %d/%d", n_done, total)
        np.save(OUT / f"emb_{shard_no:04d}.npy", E)
        pl.DataFrame(rows).write_parquet(OUT / f"index_{shard_no:04d}.parquet")
        C.log("wrote shard %04d (%d images)", shard_no, len(ids))
        shard_no += 1
    C.log("parts %d/%d done", n_done, total)


if __name__ == "__main__":
    main()
