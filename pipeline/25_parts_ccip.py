"""Identity-verified part crops embedded with an anime encoder (CCIP).

Every image of a character is checked against that character's identity before any crop is used, including
single-face pictures (a solo picture tagged with a character can still show somebody else). Three passes, resumable:
  1. faces: CCIP feature (768-d, trained for anime character identity) of every detected face in every image of the
     23_parts index (single-face: the stored box; multi-face: faces re-detected) -> faces_NNNN.npz
  2. identity: robust reference per character = mean of the single-face features within the CCIP threshold of the
     medoid (the face with most same-identity neighbours); every image gets a verdict: 'matched' (best face within the
     threshold of the reference), 'dropped', 'noref' (character without usable reference) -> identity.parquet
  3. parts: for matched images the part boxes are rebuilt around the verified face when it differs from the stored one,
     and hair / body crops are embedded with CCIP (the face feature is reused) -> emb_NNNN.npy (n x 3 x 768) + index
24_parts_probe.py reads the result with --encoder ccip, and --identity parts_ccip/identity.parquet filters the DINOv2 parts
and the crops shown in the UI to verified images.

usage: nohup uv run python -u pipeline/25_parts_ccip.py > data/logs/parts_ccip.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import sys
from importlib import util as iu
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from kazeyomi import config, db  # noqa: E402

spec = iu.spec_from_file_location("parts23", Path(__file__).resolve().parent / "23_parts.py")
P23 = iu.module_from_spec(spec)
spec.loader.exec_module(P23)
IN = C.OUT / "parts"
OUT = C.OUT / "parts_ccip"
PARTS = ["face", "hair", "body"]


def _paths(ids: list[int]) -> dict[int, str]:
    out = {}
    for chunk in C._chunks(ids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT image_id, local_path FROM image WHERE image_id IN ({q})", tuple(chunk)):
            out[r["image_id"]] = r["local_path"]
    return out


def _open(path: str | None):
    from PIL import Image

    if not path:
        return None
    try:
        return Image.open(config.PROJECT_ROOT / path).convert("RGB")
    except Exception:  # noqa: BLE001
        return None


def boxes_for_face(im, fb) -> dict:
    """Rebuild the part boxes of 23_parts.py around a given face box."""
    from imgutils.detect import detect_eyes, detect_halfbody, detect_heads

    W, H = im.size
    out = {"face": P23._expand(fb, 0.08, W, H), "face_share": round(P23._area(fb) / max(1, W * H), 4)}
    cx, cy = (fb[0] + fb[2]) / 2, (fb[1] + fb[3]) / 2
    eyes = [e for e, _, _ in detect_eyes(im) if P23._inside(((e[0] + e[2]) / 2, (e[1] + e[3]) / 2), fb)]
    eyes = sorted(eyes, key=P23._area, reverse=True)[:2]
    out["eyes"] = [P23._expand(e, 0.35, W, H) for e in eyes] or None
    fw, fh = fb[2] - fb[0], fb[3] - fb[1]
    out["mouth"] = (int(fb[0] + 0.2 * fw), int(fb[1] + 0.6 * fh), int(fb[2] - 0.2 * fw), min(H, int(fb[3] + 0.02 * fh)))
    heads = [h for h, _, _ in detect_heads(im) if P23._inside((cx, cy), h)]
    out["hair"] = P23._expand(max(heads, key=P23._area), 0.05, W, H) if heads else None
    bodies = [b for b, _, _ in detect_halfbody(im) if P23._inside((cx, cy), b)]
    out["body"] = max(bodies, key=P23._area) if bodies else None
    return out


def cos_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-9)
    return 1 - a @ b.T


def pass_faces(shards: list[Path]) -> None:
    from imgutils.detect import detect_faces
    from imgutils.metrics import ccip_batch_extract_features

    for sp in shards:
        out = OUT / sp.name.replace("index_", "faces_").replace(".parquet", ".npz")
        if out.exists():
            continue
        idx = pl.read_parquet(sp)
        ids = idx["image_id"].to_list()
        paths = _paths(ids)
        rows: list[tuple[int, int, list]] = []  # (row, face_idx, box)
        feats: list[np.ndarray] = []
        batch: list = []

        def flush():
            if batch:
                feats.extend(np.asarray(f, dtype=np.float32) for f in ccip_batch_extract_features(batch))
                batch.clear()

        for row, (iid, bj) in enumerate(zip(ids, idx["boxes"].to_list())):
            b = json.loads(bj)
            if b.get("n_faces", 0) < 1:
                continue
            im = _open(paths.get(iid))
            if im is None:
                continue
            if b.get("n_faces") == 1 and b.get("face"):
                faces = [tuple(b["face"])]
            else:
                faces = [P23._expand(f, 0.08, *im.size) for f, _, _ in detect_faces(im)]
            for k, fb in enumerate(faces[:6]):
                rows.append((row, k, list(fb)))
                batch.append(im.crop(fb))
            if len(batch) >= 32:
                flush()
            if (row + 1) % 400 == 0:
                C.log("faces %s %d/%d (%d faces)", sp.stem, row + 1, idx.height, len(rows))
        flush()
        np.savez(out, row=np.array([r for r, _, _ in rows]), face=np.array([k for _, k, _ in rows]),
                 box=np.array([bx for _, _, bx in rows], dtype=np.int32).reshape(-1, 4), feat=np.stack(feats).astype(np.float16) if feats else np.zeros((0, 768), np.float16))
        C.log("wrote %s (%d faces)", out.name, len(rows))


def _portrait_ids(image_ids: list[int]) -> set[int]:
    """Images that are the character's own AniList / MAL portrait: a reliable identity anchor."""
    out: set[int] = set()
    for chunk in C._chunks(image_ids):
        q = ",".join("?" * len(chunk))
        for r in db.all_rows(f"SELECT image_id FROM image WHERE image_id IN ({q}) AND source IN ('anilist', 'mal')", tuple(chunk)):
            out.add(r["image_id"])
    return out


def pass_identity(shards: list[Path], thr: float, min_ref: int, anchors: bool = True, min_side: int = 48) -> pl.DataFrame:
    """Reference per character: the mean of its portrait faces (AniList / MAL pictures, when --anchors) plus every
    single-face picture within the threshold of them; without a portrait, the medoid of the single-face pictures."""
    recs = []  # one per face: image_id, character_id, shard, row, face_idx, box, feat
    for sp in shards:
        idx = pl.read_parquet(sp)
        z = np.load(OUT / sp.name.replace("index_", "faces_").replace(".parquet", ".npz"))
        n_faces = [json.loads(b).get("n_faces", 0) for b in idx["boxes"].to_list()]
        for r, k, bx, f in zip(z["row"], z["face"], z["box"], z["feat"]):
            recs.append((int(idx["image_id"][int(r)]), int(idx["character_id"][int(r)]), int(idx["shard"][int(r)]), int(r), int(k), bx.tolist(), f.astype(np.float32), n_faces[int(r)]))
    C.log("identity: %d faces from %d images", len(recs), sum(1 for _ in {(a[0]) for a in recs}))
    by_char: dict[int, list[int]] = {}
    for i, rec in enumerate(recs):
        by_char.setdefault(rec[1], []).append(i)
    portraits = _portrait_ids(sorted({r[0] for r in recs})) if anchors else set()
    verdicts: dict[int, dict] = {}
    n_ref = 0
    n_anchor = 0
    def usable(i: int) -> bool:  # tiny faces (crowd scenes) carry no identity signal; they can neither form nor match a reference
        b = recs[i][5]
        return min(b[2] - b[0], b[3] - b[1]) >= min_side

    for cid, items_all in by_char.items():
        items = [i for i in items_all if usable(i)]
        if not items:
            for i in items_all:
                verdicts.setdefault(recs[i][0], {"matched": "noref"})
            continue
        single = [i for i in items if recs[i][7] == 1]
        anchor = [i for i in single if recs[i][0] in portraits]
        if anchor:  # the portrait is the character by construction; grow the reference with agreeing single-face pictures
            A = np.stack([recs[i][6] for i in anchor]).mean(0)
            F = np.stack([recs[i][6] for i in single])
            inl = cos_dist(F, A[None, :])[:, 0] <= thr
            ref = F[inl].mean(0) if inl.any() else A
            n_anchor += 1
        else:
            pool = single if len(single) >= min_ref else items  # no single-face pictures: use every face, medoid still finds the majority identity
            F = np.stack([recs[i][6] for i in pool])
            D = cos_dist(F, F)
            img = np.array([recs[i][0] for i in pool])
            same = img[:, None] == img[None, :]  # faces of one picture never confirm each other (crowd scenes are full of look-alikes)
            neigh = ((D <= thr) & ~same).sum(1)
            med = int(np.argmax(neigh))
            inliers = (D[med] <= thr)
            n_img = len(set(img[inliers].tolist()))
            if inliers.sum() < min_ref or n_img < min(2, len(set(img.tolist()))) or (len(pool) >= 3 and inliers.sum() < 2):
                for i in items:
                    verdicts.setdefault(recs[i][0], {"matched": "noref"})
                continue
            ref = F[inliers].mean(0)
        n_ref += 1
        per_image: dict[int, list[int]] = {}
        for i in items:
            per_image.setdefault(recs[i][0], []).append(i)
        for i in items_all:
            if not usable(i):
                verdicts.setdefault(recs[i][0], {"matched": "dropped", "best_dist": None, "character_id": cid, "n_faces": recs[i][7]})
        for iid, fi in per_image.items():
            d = cos_dist(np.stack([recs[i][6] for i in fi]), ref[None, :])[:, 0]
            j = int(np.argmin(d))
            ok = d[j] <= thr
            verdicts[iid] = {"matched": "matched" if ok else "dropped", "best_dist": round(float(d[j]), 4), "face_idx": recs[fi[j]][4],
                             "box": recs[fi[j]][5], "n_faces": recs[fi[j]][7], "shard": recs[fi[j]][2], "row": recs[fi[j]][3], "character_id": cid}
    df = pl.DataFrame([{"image_id": iid, **v} for iid, v in verdicts.items()]).with_columns(pl.col("box").cast(pl.List(pl.Int64), strict=False))
    counts = df["matched"].value_counts().to_dicts()
    C.log("identity verdicts: %s; %d characters with a reference (%d anchored on a portrait)", {d["matched"]: d["count"] for d in counts}, n_ref, n_anchor)
    df.write_parquet(OUT / "identity.parquet")
    return df


def pass_parts(shards: list[Path], ident: pl.DataFrame) -> None:
    from imgutils.metrics import ccip_batch_extract_features

    v = {r["image_id"]: r for r in ident.to_dicts()}
    for sp in shards:
        out_emb = OUT / sp.name.replace("index_", "emb_").replace(".parquet", ".npy")
        if (OUT / sp.name).exists():
            continue
        idx = pl.read_parquet(sp)
        ids = idx["image_id"].to_list()
        paths = _paths(ids)
        z = np.load(OUT / sp.name.replace("index_", "faces_").replace(".parquet", ".npz"))
        face_feat = {(int(r), int(k)): f.astype(np.float32) for r, k, f in zip(z["row"], z["face"], z["feat"])}
        E = np.full((idx.height, len(PARTS), 768), np.nan, dtype=np.float16)
        new_boxes, matched = [], []
        pending: list[tuple[int, int, object]] = []

        def flush():
            if pending:
                for (r_, p_, _), f in zip(pending, ccip_batch_extract_features([c for _, _, c in pending])):
                    E[r_, p_] = np.asarray(f, dtype=np.float32).astype(np.float16)
                pending.clear()

        for row, (iid, bj) in enumerate(zip(ids, idx["boxes"].to_list())):
            b = json.loads(bj)
            vd = v.get(iid)
            how = vd["matched"] if vd else "noface"
            if how != "matched":
                new_boxes.append(json.dumps({**b, "matched": how, **({"best_dist": vd["best_dist"]} if vd and "best_dist" in vd else {})}))
                matched.append(how)
                continue
            im = _open(paths.get(iid))
            if im is None:
                new_boxes.append(json.dumps({**b, "matched": "noface"}))
                matched.append("noface")
                continue
            if b.get("n_faces") == 1 and b.get("face"):
                boxes = b
            else:  # multi-face: rebuild the parts around the verified face
                fb = vd["box"]
                boxes = {**boxes_for_face(im, (fb[0], fb[1], fb[2], fb[3])), "n_faces": b.get("n_faces")}
                boxes["face"] = fb  # already expanded in pass 1
            boxes = {**boxes, "matched": "matched", "best_dist": vd["best_dist"]}
            new_boxes.append(json.dumps(boxes))
            matched.append("matched")
            E[row, 0] = face_feat.get((row, vd["face_idx"]), np.full(768, np.nan)).astype(np.float16)
            cr = P23.crops(im, boxes)
            for part in ("hair", "body"):
                if cr.get(part) is not None:
                    pending.append((row, PARTS.index(part), cr[part]))
            if len(pending) >= 32:
                flush()
            if (row + 1) % 400 == 0:
                C.log("parts %s %d/%d", sp.stem, row + 1, idx.height)
        flush()
        np.save(out_emb, E)
        idx.with_columns(pl.Series("boxes", new_boxes), pl.Series("matched", matched)).write_parquet(OUT / sp.name)
        C.log("wrote ccip shard %s (%d matched of %d)", sp.stem, matched.count("matched"), idx.height)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-ref", type=int, default=2, help="faces needed to form an identity reference")
    ap.add_argument("--thr", type=float, default=None, help="CCIP distance threshold (default: library's same-character threshold)")
    ap.add_argument("--no-anchors", action="store_true", help="do not use AniList/MAL portraits as identity anchors")
    ap.add_argument("--min-side", type=int, default=48, help="smallest face box side (px) that can form or match an identity reference")
    ap.add_argument("--identity-only", action="store_true", help="recompute identity.parquet from the cached faces and stop (then delete the emb/index shards to redo pass 3)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from imgutils.metrics import ccip_default_threshold

    thr = a.thr if a.thr is not None else float(ccip_default_threshold())
    shards = sorted(IN.glob("index_*.parquet"))
    C.log("ccip identity: %d shards, threshold %.3f", len(shards), thr)
    pass_faces(shards)
    ident = pass_identity(shards, thr, a.min_ref, anchors=not a.no_anchors, min_side=a.min_side)
    v = {r["image_id"]: r["matched"] for r in ident.select("image_id", "matched").to_dicts()}
    stale = 0
    for sp in shards:
        if not (OUT / sp.name).exists():
            continue
        old = pl.read_parquet(OUT / sp.name)
        if any(v.get(i, "noface") != m for i, m in zip(old["image_id"].to_list(), old["matched"].to_list())):
            (OUT / sp.name).unlink()
            (OUT / sp.name.replace("index_", "emb_").replace(".parquet", ".npy")).unlink(missing_ok=True)
            stale += 1
    C.log("identity changed in %d part shards (redone below)", stale)
    if a.identity_only:
        return
    pass_parts(shards, ident)
    C.log("ccip parts done")


if __name__ == "__main__":
    main()
