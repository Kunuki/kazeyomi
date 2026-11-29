"""Resumable image-embedding job for the top-N characters (background).

For each character in rank order, up to --official / --fan / --screens images per kind (best score first) are run
through a fixed anime encoder. Output under data/scratch/dere/emb/<model>/:
  emb_NNNN.npy      float16 (rows x dim)         one shard = --shard rows (default 2048)
  index_NNNN.parquet image_id, character_id, kind, source, shard, row
Already-indexed image_ids are skipped on restart, so a lid-close costs at most one shard.
Tag probabilities are NOT stored: for WD models they are recomputed from the embedding with
imgutils.tagging.convert_wd14_emb_to_prediction when needed.

usage: uv run python pipeline/20_embed_images.py [--model EVA02_Large|ViT_Large|ccip] [--provider cpu|coreml]
                                                      [--top 10000] [--official 24 --fan 24 --screens 48] [--workers 3]
Log: data/logs/embed_images.log (lines "HH:MM:SS embedded N/M (x img/s)").
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from kazeyomi import config, db  # noqa: E402


def select_images(top: int, caps: dict[str, int]) -> pl.DataFrame:
    cids = C.top_characters(top)
    rows = []
    for chunk in C._chunks(cids):
        q = ",".join("?" * len(chunk))
        rows += [tuple(r) for r in db.all_rows(
            f"SELECT image_id, character_id, kind, source, local_path, COALESCE(score, 0) score FROM image "
            f"WHERE character_id IN ({q}) AND local_path IS NOT NULL AND kind IN ('official_art','fan_art','screenshot')",
            tuple(chunk),
        )]
    df = pl.DataFrame(rows, schema=["image_id", "character_id", "kind", "source", "local_path", "score"], orient="row")
    rank = pl.DataFrame({"character_id": cids, "rank": list(range(len(cids)))})
    df = df.join(rank, on="character_id")
    # screenshots: prefer frames where the character is alone (fancaps rows carry solo in tags_json; score is 0) -> keep order by image_id
    # the AniList/MAL portrait first (identity anchor for 25_parts_ccip.py; it has no Danbooru score), then by score
    df = df.with_columns(pl.col("source").is_in(["anilist", "mal"]).cast(pl.Int8).alias("portrait"))
    df = df.sort(["character_id", "kind", "portrait", "score", "image_id"], descending=[False, False, True, True, False]).drop("portrait")
    df = df.with_columns(pl.int_range(pl.len()).over(["character_id", "kind"]).alias("n"))
    cap = pl.when(pl.col("kind") == "official_art").then(caps["official"]).when(pl.col("kind") == "fan_art").then(caps["fan"]).otherwise(caps["screens"])
    df = df.filter(pl.col("n") < cap).sort(["rank", "kind", "n"])
    return df.select(["image_id", "character_id", "kind", "source", "local_path"])


def done_ids(out: Path) -> tuple[set[int], int]:
    ids: set[int] = set()
    shards = sorted(out.glob("index_*.parquet"))
    for p in shards:
        ids.update(pl.read_parquet(p)["image_id"].to_list())
    return ids, (int(shards[-1].stem.split("_")[1]) + 1 if shards else 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EVA02_Large")
    ap.add_argument("--provider", default="cpu")
    ap.add_argument("--top", type=int, default=C.TOP_N)
    ap.add_argument("--official", type=int, default=24)
    ap.add_argument("--fan", type=int, default=24)
    ap.add_argument("--screens", type=int, default=48)
    ap.add_argument("--shard", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16, help="inference batch for GPU models")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.environ["ONNX_MODE"] = a.provider

    out = C.OUT / "emb" / a.model
    out.mkdir(parents=True, exist_ok=True)
    sel = select_images(a.top, {"official": a.official, "fan": a.fan, "screens": a.screens})
    done, shard_no = done_ids(out)
    todo = sel.filter(~pl.col("image_id").is_in(list(done)))
    if a.limit:
        todo = todo.head(a.limit)
    total = sel.height
    C.log("selected %d images (%s); %d done; %d to do; model %s provider %s",
          total, dict(sel.group_by("kind").len().iter_rows()), len(done), todo.height, a.model, a.provider)

    batch_embed = None  # set for GPU models: list[Path] -> np.ndarray (B x dim)
    if a.model == "ccip":
        from imgutils.metrics import ccip_extract_feature

        def embed(path: Path) -> np.ndarray:
            return ccip_extract_feature(path)
    elif a.model.startswith("wd_") and a.model.endswith("_mps"):
        # WD v3 tagger through timm on Apple GPU (MPS); same 1024-d pre-logits feature as the ONNX "embedding" output
        import timm
        import torch
        from PIL import Image

        repo = {"wd_eva02_mps": "SmilingWolf/wd-eva02-large-tagger-v3", "wd_vit_mps": "SmilingWolf/wd-vit-large-tagger-v3"}[a.model]
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        net = timm.create_model(f"hf-hub:{repo}", pretrained=True).eval().to(dev)
        size = net.pretrained_cfg.get("input_size", (3, 448, 448))[-1]
        torch.set_num_threads(2)

        def prep(path: Path) -> torch.Tensor:
            im = Image.open(path).convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im).convert("RGB")
            s = max(im.size)
            sq = Image.new("RGB", (s, s), (255, 255, 255))
            sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
            arr = np.asarray(sq.resize((size, size), Image.BICUBIC), dtype=np.float32)[:, :, ::-1]  # BGR, as WD expects
            return torch.from_numpy(np.ascontiguousarray((arr - 127.5) / 127.5)).permute(2, 0, 1)

        def infer(tensors: list) -> np.ndarray:
            x = torch.stack(tensors).to(dev)
            with torch.no_grad():
                f = net.forward_head(net.forward_features(x), pre_logits=True)
            return f.float().cpu().numpy()

        batch_embed = (prep, infer)

        def embed(path: Path) -> np.ndarray:  # single-image fallback
            return infer([prep(path)])[0]
    else:
        from imgutils.tagging import get_wd14_tags

        def embed(path: Path) -> np.ndarray:
            return get_wd14_tags(path, model_name=a.model, fmt="embedding")

    def work(row: tuple) -> tuple[tuple, np.ndarray | None]:
        p = config.PROJECT_ROOT / row[4]
        try:
            return row, embed(p).astype(np.float16)
        except Exception as e:  # unreadable file etc.
            C.log("fail image %s: %s", row[0], str(e)[:120])
            return row, None

    t0 = time.time()
    n_done = len(done)
    buf_rows: list[tuple] = []
    buf_emb: list[np.ndarray] = []

    def flush():
        nonlocal shard_no, buf_rows, buf_emb
        if not buf_rows:
            return
        E = np.stack(buf_emb)
        np.save(out / f"emb_{shard_no:04d}.npy", E)
        pl.DataFrame(
            {"image_id": [r[0] for r in buf_rows], "character_id": [r[1] for r in buf_rows], "kind": [r[2] for r in buf_rows],
             "source": [r[3] for r in buf_rows], "shard": [shard_no] * len(buf_rows), "row": list(range(len(buf_rows)))}
        ).write_parquet(out / f"index_{shard_no:04d}.parquet")
        shard_no += 1
        buf_rows, buf_emb = [], []

    def progress(i: int) -> None:
        if i % 500 < a.batch if batch_embed else i % 500 == 0:
            rate = i / (time.time() - t0)
            C.log("embedded %d/%d (%.1f img/s, ~%.1f h left)", n_done + i, total, rate, (todo.height - i) / max(rate, 1e-6) / 3600)

    with ThreadPoolExecutor(a.workers) as ex:
        if batch_embed is None:
            for i, (row, e) in enumerate(ex.map(work, todo.iter_rows(), chunksize=8), 1):
                if e is not None:
                    buf_rows.append(row)
                    buf_emb.append(e)
                    if len(buf_rows) >= a.shard:
                        flush()
                progress(i)
        else:
            prep, infer = batch_embed

            def prep_row(row: tuple):
                try:
                    return row, prep(config.PROJECT_ROOT / row[4])
                except Exception as e:
                    C.log("fail image %s: %s", row[0], str(e)[:120])
                    return row, None

            rows_all = list(todo.iter_rows())
            i = 0
            for s in range(0, len(rows_all), a.batch):
                prepped = [(r, t) for r, t in ex.map(prep_row, rows_all[s : s + a.batch]) if t is not None]
                if prepped:
                    feats = infer([t for _, t in prepped]).astype(np.float16)
                    for (r, _), f in zip(prepped, feats):
                        buf_rows.append(r)
                        buf_emb.append(f)
                    if len(buf_rows) >= a.shard:
                        flush()
                i += len(rows_all[s : s + a.batch])
                progress(i)
    flush()
    C.log("embedded %d/%d done in %.0f min", n_done + todo.height, total, (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
