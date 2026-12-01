"""The picture checks the locked pipeline never ran, for more general-rated solo pictures (data set extension; background job).

Candidates, fixed at the first run (data/dataset/features/candidates.parquet):
  (a) Danbooru official art, rating general, tags agree on one character, linked to one character, never face-checked;
  (b) screenshots, rating general, tags agree, one linked character, the provider's face count 1, never face-checked: per character
      in the order of the data set's screenshot cap (SHA-256 of seed and image_id), only as many as the 150-per-character cap
      can use (processed in rounds until the character has 150 eligible screenshots or runs out).
Phase "faces" (CPU): the locked pipeline's face detection (imgutils detect_faces, boxes widened 8%, as 101_v3_identity.py) and,
  for single-face pictures, the identity check with the LOCKED references: each character's reference is rebuilt exactly as
  25_parts_ccip.pass_identity built it in the v3 run (portrait anchors grown with agreeing single-face pictures, otherwise the
  medoid), checked against the locked verdicts before anything is written; a new face matches when its CCIP distance to the
  reference is within the library threshold (faces under 48 px cannot match). Old verdicts are never changed.
Phase "embed" (MPS): WD-EVA02 pre-logits of the pictures that passed (one face, identity matched), same preprocessing as
  pipeline/20_embed_images.py, float16 autocast (cosine to float32 >= 0.99999 measured on this machine).
Everything is written under data/dataset/features/ (never into data/scratch/dere/). Resumable per shard.

usage: nohup caffeinate -i -s uv run python -u dataset/features.py > data/logs/dataset_features.log 2>&1 &
       uv run python dataset/features.py --phase faces|embed|all [--limit N] [--embed-batch 8]   (--verify-only: rebuild the
       references and stop). When a GPU job runs alongside, run the phases as separate processes (faces, then embed with a small
       batch): the face phase's process holds several GB that the embedding does not need.
Log lines: "faces N/M (x img/s)" and "embed N/M (x img/s)".
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # every model is in the local cache; never download

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from kazeyomi import config  # noqa: E402

_spec = importlib.util.spec_from_file_location("dataset_build", Path(__file__).resolve().parent / "build.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)  # type: ignore[union-attr]

OUT = config.DATA_DIR / "dataset" / "features"
FACES = OUT / "faces"
EMB = OUT / "emb"
SCRATCH = B.SCRATCH
SHARD = 1000
MIN_SIDE = 48


def log(msg: str, *args) -> None:
    print(time.strftime("%H:%M:%S"), msg % args if args else msg, flush=True)


def cap_key(iid: int, seed: int = B.SEED) -> str:
    return hashlib.sha256(f"{seed}:{iid}".encode()).hexdigest()


# ----------------------------------------------------------------------------- candidates


def candidates() -> pl.DataFrame:
    p = OUT / "candidates.parquet"
    if p.exists():
        return pl.read_parquet(p)
    img = pl.read_parquet(B.OUT_LOCAL / "images.parquet")
    base = (~pl.col("face_checked") & (pl.col("tags_solo") == True) & (pl.col("n_linked_characters") == 1)  # noqa: E712
            & (pl.col("rating") == "g") & pl.col("local_path").is_not_null())
    dan = img.filter(base & (pl.col("kind") == "official_art") & (pl.col("source") == "danbooru"))
    scr = img.filter(base & (pl.col("kind") == "screenshot") & (pl.col("n_faces_provider") == 1))
    cols = ["image_id", "character_id", "kind", "source", "local_path"]
    out = pl.concat([dan.select(cols), scr.select(cols)]).with_columns(
        pl.col("image_id").map_elements(cap_key, return_dtype=pl.Utf8).alias("cap_key")).sort(["kind", "character_id", "cap_key"])
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_parquet(p)
    old = img.filter((pl.col("kind") == "screenshot") & (pl.col("solo") == True) & (pl.col("identity") == "matched"))  # noqa: E712
    old.group_by("character_id").len().write_parquet(OUT / "screenshots_eligible_before.parquet")
    log("candidates: %d Danbooru official art, %d screenshots of %d characters", dan.height, scr.height, scr["character_id"].n_unique())
    return out


# ----------------------------------------------------------------------------- the locked identity references


def _load_module(name: str, file: str):
    sys.path.insert(0, str(ROOT / "pipeline"))
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    finally:
        sys.path.remove(str(ROOT / "pipeline"))
    return mod


def _cos_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-9)
    return 1 - a @ b.T


def locked_references(thr: float, min_ref: int = 2) -> tuple[dict[int, np.ndarray], dict[int, str]]:
    """Rebuild the per-character references of the locked v3 identity run (101_v3_identity.py calling
    25_parts_ccip.pass_identity over the v2 shards then the v3 shards, portrait anchors, min side 48) and the verdicts it gave.
    Returns ({character_id: reference}, {image_id: verdict})."""
    pairs = []
    for sp in sorted((SCRATCH / "parts").glob("index_*.parquet")):
        fz = SCRATCH / "parts_ccip" / sp.name.replace("index_", "faces_").replace(".parquet", ".npz")
        if fz.exists():
            pairs.append((sp, fz))
    v3 = SCRATCH / "loli_v3" / "parts_ccip"
    pairs += [(sp, v3 / sp.name.replace("index_", "faces_").replace(".parquet", ".npz")) for sp in sorted(v3.glob("index_v3_*.parquet"))]
    iid_l, cid_l, nf_l, box_l, feat_l = [], [], [], [], []
    for sp, fz in pairs:
        idx = pl.read_parquet(sp, columns=["image_id", "character_id", "boxes"])
        z = np.load(fz)
        ids, cids = idx["image_id"].to_numpy(), idx["character_id"].to_numpy()
        nfs = np.array([json.loads(b).get("n_faces", 0) for b in idx["boxes"].to_list()])
        r = z["row"].astype(int)
        iid_l.append(ids[r]); cid_l.append(cids[r]); nf_l.append(nfs[r]); box_l.append(z["box"].reshape(-1, 4)); feat_l.append(z["feat"].astype(np.float32))
    iid, cid, nf = np.concatenate(iid_l), np.concatenate(cid_l), np.concatenate(nf_l)
    box, feat = np.concatenate(box_l), np.concatenate(feat_l)
    usable = np.minimum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]) >= MIN_SIDE
    img = pl.read_parquet(B.OUT_LOCAL / "images.parquet", columns=["image_id", "source"])
    portraits = set(img.filter(pl.col("source").is_in(["anilist", "mal"]))["image_id"].to_list())
    refs: dict[int, np.ndarray] = {}
    verdict: dict[int, str] = {}
    order = np.argsort(cid, kind="stable")
    bounds = np.flatnonzero(np.diff(cid[order])) + 1
    for grp in np.split(order, bounds):
        c = int(cid[grp[0]])
        items = grp[usable[grp]]
        if len(items) == 0:
            for i in grp:
                verdict.setdefault(int(iid[i]), "noref")
            continue
        single = items[nf[items] == 1]
        anchor = np.array([i for i in single if int(iid[i]) in portraits], dtype=int)
        if len(anchor):
            A = feat[anchor].mean(0)
            F = feat[single]
            inl = _cos_dist(F, A[None, :])[:, 0] <= thr
            ref = F[inl].mean(0) if inl.any() else A
        else:
            pool = single if len(single) >= min_ref else items
            F = feat[pool]
            D = _cos_dist(F, F)
            im = iid[pool]
            same = im[:, None] == im[None, :]
            neigh = ((D <= thr) & ~same).sum(1)
            med = int(np.argmax(neigh))
            inliers = D[med] <= thr
            n_img = len(set(im[inliers].tolist()))
            if inliers.sum() < min_ref or n_img < min(2, len(set(im.tolist()))) or (len(pool) >= 3 and inliers.sum() < 2):
                for i in items:
                    verdict.setdefault(int(iid[i]), "noref")
                continue
            ref = F[inliers].mean(0)
        refs[c] = ref
        for i in grp[~usable[grp]]:
            verdict.setdefault(int(iid[i]), "dropped")
        d = _cos_dist(feat[items], ref[None, :])[:, 0]
        best: dict[int, float] = {}
        for i, di in zip(items, d):
            best[int(iid[i])] = min(best.get(int(iid[i]), np.inf), float(di))
        for k, di in best.items():
            verdict[k] = "matched" if di <= thr else "dropped"
    return refs, verdict


def verify_references(thr: float) -> dict[int, np.ndarray]:
    refs, verdict = locked_references(thr)
    ident = pl.read_parquet(SCRATCH / "loli_v3" / "parts_ccip" / "identity.parquet", columns=["image_id", "matched"])
    locked = dict(zip(ident["image_id"].to_list(), ident["matched"].to_list()))
    common = set(locked) & set(verdict)
    agree = sum(1 for k in common if locked[k] == verdict[k])
    lm = {k for k, v in locked.items() if v == "matched"}
    rm = {k for k, v in verdict.items() if v == "matched"}
    log("locked references rebuilt for %d characters; verdicts agree on %d of %d pictures; matched: locked %d, rebuilt %d, both %d",
        len(refs), agree, len(common), len(lm), len(rm), len(lm & rm))
    if agree < 0.999 * len(common) or len(lm ^ rm) > 0.001 * len(lm):
        raise SystemExit("the rebuilt references do not reproduce the locked identity verdicts; stopping")
    return refs


# ----------------------------------------------------------------------------- phase faces


class FaceChecker:
    def __init__(self, refs: dict[int, np.ndarray], thr: float):
        self.P23 = _load_module("parts23_features", "23_parts.py")
        self.refs, self.thr = refs, thr

    def __call__(self, rows: list[tuple]) -> list[dict]:
        from imgutils.detect import detect_faces
        from imgutils.metrics import ccip_batch_extract_features
        from PIL import Image

        out, crops, where = [], [], []
        for iid, cid, kind, source, lp in rows:
            rec = {"image_id": iid, "character_id": cid, "kind": kind, "source": source, "n_faces": None, "face_x1": None, "face_y1": None,
                   "face_x2": None, "face_y2": None, "identity": None, "identity_dist": None, "error": None}
            try:
                im = Image.open(config.PROJECT_ROOT / lp).convert("RGB")
            except Exception as e:  # noqa: BLE001
                rec["error"] = str(e)[:120]
                out.append(rec)
                continue
            faces = [self.P23._expand(f, 0.08, *im.size) for f, _, _ in detect_faces(im)][:6]
            rec["n_faces"] = len(faces)
            if faces:
                fb = max(faces, key=self.P23._area)
                rec["face_x1"], rec["face_y1"], rec["face_x2"], rec["face_y2"] = (int(v) for v in fb)
            if len(faces) == 1:
                fb = faces[0]
                if min(fb[2] - fb[0], fb[3] - fb[1]) < MIN_SIDE:
                    rec["identity"] = "dropped"  # tiny face: cannot match a reference (as the locked pass)
                elif cid not in self.refs:
                    rec["identity"] = "noref"
                else:
                    crops.append(im.crop(fb))
                    where.append(len(out))
            out.append(rec)
        if crops:
            feats = np.stack([np.asarray(f, dtype=np.float32) for f in ccip_batch_extract_features(crops)])
            for k, j in enumerate(where):
                d = float(_cos_dist(feats[k:k + 1], self.refs[out[j]["character_id"]][None, :])[0, 0])
                out[j]["identity_dist"] = round(d, 4)
                out[j]["identity"] = "matched" if d <= self.thr else "dropped"
        return out


SCHEMA = {"image_id": pl.Int64, "character_id": pl.Int64, "kind": pl.Utf8, "source": pl.Utf8, "n_faces": pl.Int64, "face_x1": pl.Int64,
          "face_y1": pl.Int64, "face_x2": pl.Int64, "face_y2": pl.Int64, "identity": pl.Utf8, "identity_dist": pl.Float64, "error": pl.Utf8}


def done_faces() -> pl.DataFrame:
    parts = sorted(FACES.glob("faces_*.parquet"))
    return pl.concat([pl.read_parquet(p) for p in parts]) if parts else pl.DataFrame(schema=SCHEMA)


def phase_faces(limit: int | None = None) -> None:
    from imgutils.metrics import ccip_default_threshold

    thr = float(ccip_default_threshold())
    FACES.mkdir(parents=True, exist_ok=True)
    cand = candidates()
    refs = verify_references(thr)
    check = FaceChecker(refs, thr)
    done = done_faces()
    seen = set(done["image_id"].to_list())
    shard_no = len(list(FACES.glob("faces_*.parquet")))
    buf: list[dict] = []
    n_new = 0
    t0 = time.time()

    def flush():
        nonlocal shard_no, buf
        if buf:
            pl.DataFrame(buf, schema=SCHEMA).write_parquet(FACES / f"faces_{shard_no:04d}.parquet")
            shard_no += 1
            buf = []

    def run(rows: list[tuple], total_hint: int) -> list[dict]:
        nonlocal n_new
        res = []
        for s in range(0, len(rows), 32):
            r = check(rows[s:s + 32])
            res += r
            buf.extend(r)
            n_new += len(r)
            if len(buf) >= SHARD:
                flush()
            if n_new % 512 < 32:
                rate = n_new / max(time.time() - t0, 1e-6)
                log("faces %d new this run, %d done in total (%.1f img/s, ~%.1f h left for this stage)", n_new, len(seen) + n_new, rate,
                    max(total_hint - n_new, 0) / max(rate, 1e-6) / 3600)
            if limit and n_new >= limit:
                break
        return res

    # (a) Danbooru official art: all of them
    dan = cand.filter((pl.col("kind") == "official_art") & ~pl.col("image_id").is_in(list(seen)))
    log("faces: %d Danbooru posts to check (%d already done)", dan.height, len(seen))
    run([tuple(r) for r in dan.select("image_id", "character_id", "kind", "source", "local_path").iter_rows()], dan.height)
    flush()
    if limit and n_new >= limit:
        return
    # (b) screenshots in rounds, per character in cap order until 150 eligible
    scr = cand.filter(pl.col("kind") == "screenshot")
    before = dict(pl.read_parquet(OUT / "screenshots_eligible_before.parquet").iter_rows())
    queues = {c: g.sort("cap_key").select("image_id", "character_id", "kind", "source", "local_path").rows() for (c,), g in scr.group_by("character_id")}
    for rnd in range(1, 50):
        done = done_faces()
        dn = done.filter(pl.col("kind") == "screenshot")
        seen = set(done["image_id"].to_list())
        ok = dn.filter((pl.col("n_faces") == 1) & (pl.col("identity") == "matched"))
        elig = dict(ok.group_by("character_id").len().iter_rows())
        rate = max(0.2, ok.height / dn.height) if dn.height >= 200 else 0.55
        work = []
        for c, q in queues.items():
            need = B.SCREENSHOT_CAP - before.get(c, 0) - elig.get(c, 0)
            if need <= 0:
                continue
            rest = [r for r in q if r[0] not in seen]
            work += rest[: math.ceil(need / rate)]
        if not work:
            break
        log("screenshots round %d: %d to check (pass rate so far %.2f, %d characters still short)", rnd, len(work), rate,
            sum(1 for c in queues if B.SCREENSHOT_CAP - before.get(c, 0) - elig.get(c, 0) > 0))
        run(work, len(work))
        flush()
        if limit and n_new >= limit:
            return
    log("faces done: %d pictures checked in total", done_faces().height)


# ----------------------------------------------------------------------------- phase embed


def phase_embed(limit: int | None = None, batch: int = 16) -> None:
    import timm
    import torch
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    EMB.mkdir(parents=True, exist_ok=True)
    faces = done_faces().filter((pl.col("n_faces") == 1) & (pl.col("identity") == "matched"))
    cand = candidates().select("image_id", "local_path")
    done = set()
    shard_no = 0
    for p in sorted(EMB.glob("index_*.parquet")):
        done.update(pl.read_parquet(p)["image_id"].to_list())
        shard_no = int(p.stem.split("_")[1]) + 1
    todo = faces.filter(~pl.col("image_id").is_in(list(done))).join(cand, on="image_id").sort("image_id")
    if limit:
        todo = todo.head(limit)
    log("embed: %d pictures to embed (%d done)", todo.height, len(done))
    if not todo.height:
        return
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = timm.create_model("hf-hub:SmilingWolf/wd-eva02-large-tagger-v3", pretrained=True).eval().to(dev)
    size = net.pretrained_cfg.get("input_size", (3, 448, 448))[-1]

    def prep(lp: str):  # identical to pipeline/20_embed_images.py
        im = Image.open(config.PROJECT_ROOT / lp).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
        s = max(im.size)
        sq = Image.new("RGB", (s, s), (255, 255, 255))
        sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
        arr = np.asarray(sq.resize((size, size), Image.BICUBIC), dtype=np.float32)[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray((arr - 127.5) / 127.5)).permute(2, 0, 1)

    rows = todo.select("image_id", "character_id", "local_path").rows()
    buf_r, buf_e = [], []
    t0 = time.time()

    def flush():
        nonlocal shard_no, buf_r, buf_e
        if buf_r:
            np.save(EMB / f"emb_{shard_no:04d}.npy", np.stack(buf_e).astype(np.float16))
            pl.DataFrame({"image_id": [r[0] for r in buf_r], "character_id": [r[1] for r in buf_r], "shard": [shard_no] * len(buf_r),
                          "row": list(range(len(buf_r)))}).write_parquet(EMB / f"index_{shard_no:04d}.parquet")
            shard_no += 1
            buf_r, buf_e = [], []

    with ThreadPoolExecutor(3) as ex:
        nxt = ex.map(lambda r: (r, prep(r[2])), rows)
        pending = []
        for i, item in enumerate(nxt, 1):
            pending.append(item)
            if len(pending) == batch or i == len(rows):
                x = torch.stack([t for _, t in pending]).to(dev)
                with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "mps"):
                    f = net.forward_head(net.forward_features(x), pre_logits=True)
                buf_r += [r for r, _ in pending]
                buf_e += list(f.float().cpu().numpy())
                pending = []
                if len(buf_r) >= 2048:
                    flush()
            if i % 512 == 0:
                rate = i / (time.time() - t0)
                log("embed %d/%d (%.1f img/s, ~%.1f h left)", i, len(rows), rate, (len(rows) - i) / rate / 3600)
    flush()
    log("embed done: %d pictures", len(rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["faces", "embed", "all"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--embed-batch", type=int, default=16, help="pictures per WD-EVA02 batch (smaller uses less GPU memory)")
    a = ap.parse_args()
    if a.verify_only:
        from imgutils.metrics import ccip_default_threshold

        verify_references(float(ccip_default_threshold()))
        return
    if a.phase in ("faces", "all"):
        phase_faces(a.limit)
    if a.phase in ("embed", "all"):
        phase_embed(a.limit, batch=a.embed_batch)
    log("features finished")


if __name__ == "__main__":
    main()
