"""Art style pillar, step A2: embed a picture set with one candidate model. Resumable; one GPU job at a time.

Models (--model):
  wd       M1  WD-EVA02 Large tagger v3, pre-logits (1024-d). Same input as pipeline/20_embed_images.py (white square, 448 px).
  dinov2   M3  facebook/dinov2-base: [CLS | mean of patch tokens | std of patch tokens] (3 x 768). The patch statistics are the
               classical "style = feature statistics" reading and carry less of what is shown than the CLS token.
  siglip2  M3  google/siglip2-base-patch16-224 vision tower: [pooled | patch mean | patch std] (3 x 768).
Screenshots are 16:9; for dinov2 / siglip2 the picture is resized to the model's square input without padding or cropping, so
no letterbox border enters the statistics (distortion is the same for every show).

Output: data/experiments/art_style/emb/<model>/<set>/emb_NNNN.npy (float16) + index_NNNN.parquet (pic_id, shard, row)

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/art_style/embed.py --model wd --set pilot [--limit N] [--batch 16]
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anime_meta"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import meta_common as M  # noqa: E402

OUT = M.ROOT / "data" / "experiments" / "art_style"
SHARD = 2048
HF = {"dinov2": "facebook/dinov2-base", "siglip2": "google/siglip2-base-patch16-224"}
PARTS = {"wd": ["pre_logits"], "dinov2": ["cls", "patch_mean", "patch_std"], "siglip2": ["pooled", "patch_mean", "patch_std"]}


def load(model: str, dev: str):
    """(net, prep, forward): prep(path) -> CHW float tensor; forward(batch) -> (n, d) float tensor."""
    import torch
    from PIL import Image

    if model == "wd":
        import timm
        net = timm.create_model("hf-hub:SmilingWolf/wd-eva02-large-tagger-v3", pretrained=True).eval().to(dev)
        size = net.pretrained_cfg.get("input_size", (3, 448, 448))[-1]

        def prep(path: Path):  # identical to pipeline/20_embed_images.py
            im = Image.open(path).convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("RGB")
            s = max(im.size)
            sq = Image.new("RGB", (s, s), (255, 255, 255))
            sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
            arr = np.asarray(sq.resize((size, size), Image.BICUBIC), dtype=np.float32)[:, :, ::-1]
            return torch.from_numpy(np.ascontiguousarray((arr - 127.5) / 127.5)).permute(2, 0, 1)

        def forward(x):
            return net.forward_head(net.forward_features(x), pre_logits=True)

        return net, prep, forward

    from transformers import AutoModel
    net = AutoModel.from_pretrained(HF[model])
    if model == "siglip2":
        net = net.vision_model
        size, mean, std = 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    else:
        size, mean, std = 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    net = net.eval().to(dev)
    mean_a, std_a = np.asarray(mean, np.float32), np.asarray(std, np.float32)

    def prep(path: Path):
        im = Image.open(path).convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("RGB")
        arr = np.asarray(im.resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
        return torch.from_numpy(np.ascontiguousarray((arr - mean_a) / std_a)).permute(2, 0, 1)

    def forward(x):
        out = net(pixel_values=x)
        h = out.last_hidden_state
        if model == "dinov2":
            head, patches = h[:, 0], h[:, 1:]
        else:
            head, patches = out.pooler_output, h
        return torch.cat([head, patches.mean(1), patches.float().std(1).to(head.dtype)], dim=1)

    return net, prep, forward


def store_dir(model: str, name: str) -> Path:
    return OUT / "emb" / model / name


def load_store(model: str, name: str) -> tuple[list[str], np.ndarray]:
    """(pic ids, float32 matrix) of everything embedded so far."""
    d = store_dir(model, name)
    ids, mats = [], []
    for p in sorted(d.glob("index_*.parquet")):
        ids += pl.read_parquet(p)["pic_id"].to_list()
        mats.append(np.load(d / p.name.replace("index_", "emb_").replace(".parquet", ".npy")))
    return ids, (np.concatenate(mats).astype(np.float32) if mats else np.zeros((0, 0), np.float32))


def run(model: str, name: str, limit: int | None, batch: int) -> None:
    import torch

    pics = pl.read_parquet(OUT / f"{name}_pictures.parquet")
    d = store_dir(model, name)
    d.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    shard_no = 0
    for p in sorted(d.glob("index_*.parquet")):
        done.update(pl.read_parquet(p)["pic_id"].to_list())
        shard_no = int(p.stem.split("_")[1]) + 1
    rows = [(i, lp) for i, lp in pics.select("pic_id", "local_path").iter_rows() if i not in done][:limit]
    M.log("embed %s / %s: %d pictures to do (%d done)", model, name, len(rows), len(done))
    if not rows:
        return
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    _, prep, forward = load(model, dev)
    buf_i: list[str] = []
    buf_e: list[np.ndarray] = []
    t0 = time.time()

    def flush() -> None:
        nonlocal shard_no, buf_i, buf_e
        if buf_i:
            np.save(d / f"emb_{shard_no:04d}.npy", np.stack(buf_e).astype(np.float16))
            pl.DataFrame({"pic_id": buf_i, "shard": [shard_no] * len(buf_i), "row": list(range(len(buf_i)))}).write_parquet(d / f"index_{shard_no:04d}.parquet")
            shard_no += 1
            buf_i, buf_e = [], []

    def safe(r):
        try:
            return r[0], prep(M.ROOT / r[1])
        except Exception as e:  # noqa: BLE001  (a broken file is skipped, not fatal)
            M.log("skipped %s: %s", r[1], str(e)[:80])
            return r[0], None

    pending: list = []
    def prepared(ex):  # Executor.map queues its whole input at once, so feed it 256 pictures at a time (bounded memory)
        for k in range(0, len(rows), 256):
            yield from ex.map(safe, rows[k:k + 256])

    with ThreadPoolExecutor(3) as ex:
        for i, item in enumerate(prepared(ex), 1):
            if item[1] is not None:
                pending.append(item)
            if len(pending) == batch or (i == len(rows) and pending):
                x = torch.stack([t for _, t in pending]).to(dev)
                with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "mps"):
                    f = forward(x)
                buf_i += [k for k, _ in pending]
                buf_e += list(f.float().cpu().numpy())
                pending = []
                if len(buf_i) >= SHARD:
                    flush()
            if i % 512 == 0:
                rate = i / (time.time() - t0)
                M.log("  %d / %d (%.1f img/s, ~%.1f h left)", i, len(rows), rate, (len(rows) - i) / rate / 3600)
    flush()
    M.log("embed %s done: %d pictures in %.0f s", model, len(rows), time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(PARTS))
    ap.add_argument("--set", default="pilot")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    run(a.model, a.set, a.limit, a.batch)
