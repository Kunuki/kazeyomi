"""The image -> profile reader: one picture in, the estimated profile out (dere types, personality, loli scale).

Self-contained: needs only the weights next to this file (weights/reader.safetensors, weights/reader.json; written by
train_reader.py) and the WD-EVA02 tagger from the Hugging Face cache (downloaded on first use). Nothing but the picture goes in.

    from reader import Reader, open_picture
    r = Reader()
    result = r.read([open_picture(open("picture.png", "rb").read())])[0]

usage: PYTHONDONTWRITEBYTECODE=1 uv run python experiments/image_profile/reader.py picture.png [more pictures]
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

WEIGHTS = Path(__file__).resolve().parent / "weights"
TAGGER = "SmilingWolf/wd-eva02-large-tagger-v3"
SIZE = 448
MAX_PIXELS = 250_000_000  # larger pictures are refused (memory)
MAX_SIDE = 2048  # longer sides are reduced before the square is built (the model sees 448 px anyway)
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class PictureError(ValueError):
    """The file cannot be read as a picture; the message is meant for the person who uploaded it."""


def open_picture(data: bytes) -> Image.Image:
    """Any picture file -> an upright RGB picture on a white background. Handles every size (very large ones are reduced while
    decoding), transparency, palettes, CMYK, 16-bit and greyscale pictures, phone rotation (EXIF) and animations (first frame)."""
    if not data:
        raise PictureError("The file is empty.")
    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height > MAX_PIXELS:
            raise PictureError(f"The picture is too large ({im.width:,} × {im.height:,} pixels; the limit is {MAX_PIXELS // 1_000_000} megapixels).")
        if im.format == "JPEG" and max(im.size) > 2 * MAX_SIDE:
            im.draft("RGB", (MAX_SIDE, MAX_SIDE))  # decode a huge JPEG at reduced size
        if getattr(im, "n_frames", 1) > 1:
            im.seek(0)
        im.load()
    except PictureError:
        raise
    except Image.DecompressionBombError:
        raise PictureError(f"The picture is too large (the limit is {MAX_PIXELS // 1_000_000} megapixels).") from None
    except Exception:
        raise PictureError("This file could not be read as a picture (supported: PNG, JPEG, WebP, GIF, BMP, TIFF, AVIF).") from None
    try:
        im = ImageOps.exif_transpose(im) or im
    except Exception:
        pass
    if im.mode in ("I;16", "I;16L", "I;16B", "I", "F"):  # 16-bit / float greyscale: scale to 8 bits
        a = np.asarray(im, dtype=np.float64)
        lo, hi = float(a.min()), float(a.max())
        im = Image.fromarray(((a - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(a)).astype(np.uint8), "L")
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    im = im.convert("RGB")
    if im.width < 1 or im.height < 1:
        raise PictureError("The picture has no pixels.")
    return im


def to_square(im: Image.Image) -> Image.Image:
    """The tagger's framing: the whole picture, centred on a white square, 448 px."""
    if max(im.size) > MAX_SIDE:
        s = MAX_SIDE / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BICUBIC)
    s = max(im.size)
    sq = Image.new("RGB", (s, s), (255, 255, 255))
    sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return sq.resize((SIZE, SIZE), Image.BICUBIC)


def to_input(im: Image.Image) -> np.ndarray:
    arr = np.asarray(to_square(im), dtype=np.float32)[:, :, ::-1]  # BGR
    return np.ascontiguousarray(((arr - 127.5) / 127.5).transpose(2, 0, 1))


def gelu(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf

    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


class Head:
    """The trained part: tagger embedding (n x 1024) -> 73 outputs in 0..1, and their presentation."""

    def __init__(self, folder: Path = WEIGHTS):
        from safetensors.numpy import load_file

        self.w = load_file(str(folder / "reader.safetensors"))
        self.card = json.loads((folder / "reader.json").read_text())
        self.names = self.card["outputs"]
        self.grid = np.linspace(0, 1, 101)

    def __call__(self, emb: np.ndarray) -> np.ndarray:
        x = (emb.astype(np.float32) - self.w["input.mean"]) / self.w["input.spread"]
        h = gelu(x @ self.w["hidden.weight"].T + self.w["hidden.bias"])
        z = h @ self.w["out.weight"].T + self.w["out.bias"]
        return 1.0 / (1.0 + np.exp(-z))

    def _rank(self, key: str, value: float) -> float:
        """Share of held-out pictures with a lower value (0..1)."""
        return float(np.interp(value, self.card["quantiles"][key], self.grid))

    def _typical(self, key: str) -> float:
        return float(self.card["quantiles"][key][50])

    def describe(self, p: np.ndarray) -> dict:
        """One picture's 73 outputs -> the three groups, each value with what is typical, where it ranks among held-out pictures
        and how reliable that output is (AUC on held-out franchises from one picture; None where too few characters to measure)."""
        v = {n: float(x) for n, x in zip(self.names, p)}
        rel = self.card["reliability"]
        arche = [{"key": d["key"], "name": d["name"], "score": round(v[d["key"]], 4), "typical": round(self._typical(d["key"]), 4),
                  "rank": round(self._rank(d["key"], v[d["key"]]), 3), "reliability": rel.get(d["key"])} for d in self.card["dere_types"]]
        arche.sort(key=lambda a: (-a["rank"], -a["score"]))  # what stands out against the typical picture first
        pers = []
        for f in self.card["facets"]:
            hi, lo = v[f"{f['key']}_high"], v[f"{f['key']}_low"]
            val = hi - lo
            typ = self._typical(f["key"])
            lean = "high" if val >= typ else "low"
            pers.append({"key": f["key"], "low": f["low"], "high": f["high"], "high_score": round(hi, 4), "low_score": round(lo, 4),
                         "value": round(val, 4), "typical": round(typ, 4), "rank": round(self._rank(f["key"], val), 3),
                         "leans": f[lean], "reliability": rel.get(f"{f['key']}_{lean}"),
                         "reliability_low": rel.get(f"{f['key']}_low"), "reliability_high": rel.get(f"{f['key']}_high")})
        pers.sort(key=lambda r: -abs(r["rank"] - 0.5))
        loli = {"p": round(v["loli_p"], 4), "typical": round(self._typical("loli_p"), 4), "rank": round(self._rank("loli_p", v["loli_p"]), 3),
                "reliability": rel.get("loli_p")}
        return {"archetypes": arche, "personality": pers, "loli": loli}


class Reader:
    """Tagger + head. Thread-safe (one picture batch at a time)."""

    def __init__(self, device: str | None = None):
        import timm
        import torch
        from huggingface_hub import hf_hub_download

        self.torch = torch
        self.head = Head()
        self.dev = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        prev = os.environ.get("HF_HUB_OFFLINE")
        try:  # the local copy first; download only when it is missing
            os.environ["HF_HUB_OFFLINE"] = "1"
            self.net = timm.create_model(f"hf-hub:{TAGGER}", pretrained=True)
            tags = hf_hub_download(TAGGER, "selected_tags.csv", local_files_only=True)
        except Exception:
            os.environ.pop("HF_HUB_OFFLINE", None)
            self.net = timm.create_model(f"hf-hub:{TAGGER}", pretrained=True)
            tags = hf_hub_download(TAGGER, "selected_tags.csv")
        finally:
            if prev is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev
        self.net = self.net.eval().to(self.dev)
        with open(tags, newline="") as fh:
            self.tag_index = {r["name"]: i for i, r in enumerate(csv.DictReader(fh))}
        self.lock = threading.Lock()

    def embed(self, pictures: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        """-> (embeddings n x 1024, the tagger's own tag probabilities n x tags)."""
        torch = self.torch
        x = torch.from_numpy(np.stack([to_input(im) for im in pictures])).to(self.dev)
        with self.lock, torch.no_grad(), torch.autocast(self.dev, dtype=torch.float16, enabled=self.dev == "mps"):
            f = self.net.forward_head(self.net.forward_features(x), pre_logits=True)
            t = torch.sigmoid(self.net.head(f).float())
        return f.float().cpu().numpy(), t.cpu().numpy()

    def notes(self, tags: np.ndarray) -> list[str]:
        """What the tagger sees that makes the estimate less trustworthy (the model was trained on anime pictures of one character)."""
        def p(name):
            return float(tags[self.tag_index[name]]) if name in self.tag_index else 0.0
        out = []
        if p("no_humans") > 0.5:
            out.append("No character found in this picture; the estimate is not meaningful.")
        elif p("solo") < 0.5 and max(p("multiple_girls"), p("multiple_boys"), p("2girls"), p("2boys"), p("1girl") * p("1boy")) > 0.3:
            out.append("This picture seems to show more than one character; the model was trained on pictures of a single character.")
        if max(p("photo_(medium)"), p("realistic"), p("photorealistic")) > 0.5:
            out.append("This looks like a photograph or realistic art; the model was trained on anime-style pictures.")
        return out

    def read(self, pictures: list[Image.Image]) -> list[dict]:
        emb, tags = self.embed(pictures)
        P = self.head(emb)
        return [{**self.head.describe(p), "notes": self.notes(t), "outputs": {n: round(float(x), 4) for n, x in zip(self.head.names, p)}}
                for p, t in zip(P, tags)]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    r = Reader()
    for path in sys.argv[1:]:
        try:
            im = open_picture(Path(path).read_bytes())
        except (PictureError, OSError) as e:
            print(f"{path}: {e}")
            continue
        d = r.read([im])[0]
        print(f"{path}  ({im.width} × {im.height})")
        for n in d["notes"]:
            print("  note:", n)
        print("  dere types:  " + ", ".join(f"{a['name']} {a['score']:.2f}" for a in d["archetypes"][:5]))
        print("  personality: " + ", ".join(f"{f['leans']} (top {max(1, round(100 * (1 - abs(f['rank'] - 0.5) * 2) / 2))}%)" for f in d["personality"][:6]))
        print(f"  loli scale:  {d['loli']['p']:.2f}")


if __name__ == "__main__":
    main()
