"""Read any picture with the image -> profile heads: personality poles, dere types and the loli / shota design probability.

The picture goes through the same WD-EVA02 encoder and preprocessing as the locked pipeline (pipeline/20_embed_images.py:
alpha on white, padded to a white square, 448 px bicubic, BGR, scaled to [-1, 1], pre-logits). The weights come from the local
Hugging Face cache only (HF_HUB_OFFLINE); nothing is downloaded. A picture of the data set can also be read from its stored
embedding (--image-id), without the encoder.

Use it on pictures that show one character. The text-only model is the honest personality reader; the fused model and the loli
head partly read the pipeline's own picture models back (see README.md).

usage: uv run python experiments/image_profile/predict.py PICTURE [PICTURE ...] [--top 8] [--json]
       uv run python experiments/image_profile/predict.py --image-id 12345 [--json]
       uv run python experiments/image_profile/predict.py --verify 8      (encode stored pictures again, compare with the store)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download: the encoder must already be in the local cache
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import ip_common as K  # noqa: E402

ENCODER = "hf-hub:SmilingWolf/wd-eva02-large-tagger-v3"


class Encoder:
    def __init__(self):
        import timm
        import torch

        self.torch = torch
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        try:
            self.net = timm.create_model(ENCODER, pretrained=True).eval().to(self.dev)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"WD-EVA02 weights are not in the local cache ({e}); use --image-id to read stored embeddings") from e
        self.size = self.net.pretrained_cfg.get("input_size", (3, 448, 448))[-1]

    def prep(self, path: Path):
        from PIL import Image

        im = Image.open(path).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
        s = max(im.size)
        sq = Image.new("RGB", (s, s), (255, 255, 255))
        sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
        arr = np.asarray(sq.resize((self.size, self.size), Image.BICUBIC), dtype=np.float32)[:, :, ::-1]  # BGR, as WD expects
        return self.torch.from_numpy(np.ascontiguousarray((arr - 127.5) / 127.5)).permute(2, 0, 1)

    def __call__(self, paths: list[Path]) -> np.ndarray:
        out = []
        for s in range(0, len(paths), 8):
            x = self.torch.stack([self.prep(p) for p in paths[s:s + 8]]).to(self.dev)
            with self.torch.no_grad():
                f = self.net.forward_head(self.net.forward_features(x), pre_logits=True)
            out.append(f.float().cpu().numpy())
        return np.vstack(out)


def load_models(models_dir: Path = K.OUT / "models") -> tuple[dict, dict]:
    if not (models_dir / "text.pt").exists():
        raise SystemExit(f"no trained heads under {models_dir}: run experiments/image_profile/train.py first")
    fits = {w: K.load_fit(models_dir / f"{w}.pt") for w in ("text", "full")}
    typical = json.loads((models_dir / "typical.json").read_text()) if (models_dir / "typical.json").exists() else {}
    return fits, typical


def read(X: np.ndarray, fits: dict) -> dict[str, np.ndarray]:
    return {w: K.predict(f, X.astype(np.float32)) for w, f in fits.items()}


def describe(pred: dict[str, np.ndarray], i: int, fits: dict, typical: dict, display: dict, top: int) -> dict:
    """The strongest readings of picture i: poles and dere types by how far they sit above the typical prediction."""
    out: dict = {}
    for w in ("text", "full"):
        names = fits[w].names
        p = pred[w][i]
        typ = np.array([typical.get(w, {}).get(n, 0.0) for n in names])
        rec = {"loli_p": round(float(p[names.index("loli_p")]), 3)}
        for kind, pre in (("pole", ""), ("dere", "dere_")):
            idx = [j for j, n in enumerate(names) if (n.startswith("dere_") if kind == "dere" else n in display)]
            lift = p[idx] - typ[idx]
            order = [idx[k] for k in np.argsort(-lift)[:top]]
            rec["poles" if kind == "pole" else "dere"] = [{"name": display.get(names[j], names[j][len(pre):]), "key": names[j], "p": round(float(p[j]), 3), "typical": round(float(typ[j]), 3)} for j in order]
        rec["all"] = {n: round(float(v), 4) for n, v in zip(names, p)}
        out[w] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Read pictures with the image -> profile heads")
    ap.add_argument("pictures", nargs="*", type=Path)
    ap.add_argument("--image-id", type=int, nargs="*", default=[], help="pictures of the data set, read from their stored embeddings")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--verify", type=int, default=0, help="encode N stored usable pictures from their files and compare with the stored embeddings")
    a = ap.parse_args()
    if a.verify:
        pics = K.usable_pictures().sample(a.verify, seed=K.SEED)
        stored = K.load_embeddings(pics)
        enc = Encoder()
        new = enc([K.ROOT / p for p in pics["local_path"].to_list()])
        cos = (stored * new).sum(1) / (np.linalg.norm(stored, axis=1) * np.linalg.norm(new, axis=1))
        fits, _ = load_models()
        d = np.abs(read(stored, fits)["text"] - read(new, fits)["text"]).max()
        print(f"cosine (stored vs re-encoded) min {cos.min():.5f} mean {cos.mean():.5f}; largest difference of a text-only prediction {d:.4f}")
        return
    fits, typical = load_models()
    display = K.pole_display([])
    items: list[tuple[str, np.ndarray]] = []
    if a.image_id:
        img = pl.read_parquet(K.IMAGES, columns=["image_id", "character_id", "emb_store", "emb_shard", "emb_row", "local_path"]).filter(
            pl.col("image_id").is_in(a.image_id) & pl.col("emb_shard").is_not_null())
        missing = set(a.image_id) - set(img["image_id"].to_list())
        if missing:
            print(f"no stored embedding for {sorted(missing)}", file=sys.stderr)
        X = K.load_embeddings(img)
        items += [(f"image {i} (character {c}, stored embedding)", X[k]) for k, (i, c) in enumerate(img.select("image_id", "character_id").iter_rows())]
    if a.pictures:
        enc = Encoder()
        X = enc(a.pictures)
        items += [(str(p), X[k]) for k, p in enumerate(a.pictures)]
    if not items:
        ap.error("give picture files or --image-id")
    pred = read(np.stack([x for _, x in items]), fits)
    results = []
    for i, (name, _) in enumerate(items):
        r = describe(pred, i, fits, typical, display, a.top)
        results.append({"picture": name, **r})
        if a.json:
            continue
        t, f = r["text"], r["full"]
        print(f"\n{name}")
        print(f"  loli / shota design p {f['loli_p']:.2f} (typical {typical.get('full', {}).get('loli_p', float('nan')):.2f}; partly the loli model reading itself back)")
        print("  personality, text-only model (the honest reader): poles most above typical")
        for x in t["poles"]:
            print(f"    {x['name']:24s} {x['p']:.2f}  (typical {x['typical']:.2f})")
        print("  dere types, text-only model: " + ", ".join(f"{x['name']} {x['p']:.2f} ({x['typical']:.2f})" for x in t["dere"]))
        print("  fused model (circular) poles: " + ", ".join(f"{x['name']} {x['p']:.2f}" for x in f["poles"][:5]))
    if a.json:
        print(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
