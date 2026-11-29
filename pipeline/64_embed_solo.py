"""WD-EVA02 pre-logits for every local Danbooru post that shows one character alone (reviewer, 2026-11-13, option 2: score the loli
design on illustrations, the domain the design model was trained on, instead of AniList / MAL screenshot portraits).

Selection: source danbooru, tags_json present, local file, `solo` among the general tags, at most one character tag; posts already in
the wd_eva02_mps store are skipped. Same model and preprocessing as 20_embed_images.py / 62_design_set.py. Resumable.
Output: data/scratch/dere/emb/danbooru_solo/emb_XXXX.npy + index_XXXX.parquet (image_id, character_id, shard, row)
usage: uv run python pipeline/64_embed_solo.py [--batch 16]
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
import imgfeat as F  # noqa: E402
from kazeyomi import config, db  # noqa: E402

OUT = C.OUT / "emb" / "danbooru_solo"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    import timm
    import torch
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    in_store = set(F.index("wd_eva02_mps")["image_id"].to_list())
    done, shard_no = set(), 0
    for p in sorted(OUT.glob("index_*.parquet")):
        done.update(pl.read_parquet(p)["image_id"].to_list()); shard_no = int(p.stem.split("_")[1]) + 1
    todo = []
    for r in db.all_rows("SELECT image_id, character_id, local_path, tags_json FROM image WHERE source='danbooru' AND tags_json IS NOT NULL AND local_path IS NOT NULL"):
        if r["image_id"] in in_store or r["image_id"] in done:
            continue
        tj = json.loads(r["tags_json"])
        if "solo" in set((tj.get("general") or "").split()) and len((tj.get("character") or "").split()) <= 1:
            todo.append((r["image_id"], r["character_id"], r["local_path"]))
    C.log("danbooru solo posts: %d to embed (%d done earlier, %d already in the wd_eva02 store skipped)", len(todo), len(done), len(in_store))
    if not todo:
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

    rows, embs, t0 = [], [], time.time()

    def flush():
        nonlocal shard_no, rows, embs
        if not rows:
            return
        np.save(OUT / f"emb_{shard_no:04d}.npy", np.stack(embs))
        pl.DataFrame({"image_id": [r[0] for r in rows], "character_id": [r[1] for r in rows], "shard": [shard_no] * len(rows), "row": list(range(len(rows)))}).write_parquet(OUT / f"index_{shard_no:04d}.parquet")
        shard_no += 1; rows, embs = [], []

    for s in range(0, len(todo), a.batch):
        chunk = todo[s: s + a.batch]
        ts, ok = [], []
        for r in chunk:
            try:
                ts.append(prep(config.PROJECT_ROOT / r[2])); ok.append(r)
            except Exception as e:  # unreadable file
                C.log("fail %s: %s", r[0], str(e)[:100])
        if ts:
            with torch.no_grad():
                f = net.forward_head(net.forward_features(torch.stack(ts).to(dev)), pre_logits=True).float().cpu().numpy()
            rows += ok; embs += [e.astype(np.float16) for e in f]
        if len(rows) >= 2048:
            flush()
        if (s // a.batch) % 100 == 0:
            n = s + len(chunk); rate = n / max(time.time() - t0, 1e-6)
            C.log("embedded %d/%d (%.1f img/s, ~%.1f h left)", n, len(todo), rate, (len(todo) - n) / max(rate, 1e-6) / 3600)
    flush()
    C.log("danbooru solo embeddings done: %d images in %.0f min", len(todo), (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
