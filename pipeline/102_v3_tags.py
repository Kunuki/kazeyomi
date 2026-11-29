"""Loli / shota model v3, step 3 (idea E): the WD tagger's own tag probabilities for every embedded image.

The WD-EVA02 tagger was trained on millions of Danbooru posts; its tag head is a fixed linear layer + sigmoid on the same 1024-d
pre-logits that v2's design model reads, so the probabilities are recomputed from the stored embeddings (no new image pass,
imgutils convert_wd14_emb_to_prediction, threshold 0 = every tag). What this adds over v2: (a) a design reading learnt from far
more labelled data than v2's ~17k training posts, (b) readable per-image evidence ("tagger: child 0.81, flat_chest 0.66"), and
(c) guard tags: chibi (super-deformed drawings look childlike whatever the age), no_humans / animal, multi-person counts.
It is not new information about the image (a linear read-out of the same embedding), so v3 uses it as features next to the
embedding model, not as an independent witness.
Output: data/scratch/dere/loli_v3/tags.parquet (image_id, character_id, kind, source, one float column per tag in TAGS).

usage: uv run python pipeline/102_v3_tags.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import imgfeat as F  # noqa: E402

TAGS = ["loli", "shota", "child", "petite", "flat_chest", "small_breasts", "medium_breasts", "large_breasts", "huge_breasts",
        "mature_female", "mature_male", "aged_down", "aged_up", "old_woman", "old_man", "tall", "curvy", "muscular", "muscular_female",
        "randoseru", "kindergarten_uniform", "school_uniform", "serafuku", "oppai_loli", "height_difference", "chibi", "no_humans",
        "animal", "1girl", "1boy", "solo", "multiple_girls", "multiple_boys", "facial_hair", "beard", "toddler", "baby"]


def tag_head(tags: list[str] = TAGS) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The tagger's own head restricted to `tags`: (W 1024 x k, b k, tags found). p = sigmoid(emb @ W + b), exactly what
    convert_wd14_emb_to_prediction computes, without building an 8k-tag dict per image."""
    from imgutils.tagging.wd14 import _get_wd14_labels, _get_wd14_weights
    z = _get_wd14_weights("EVA02_Large"); names = list(_get_wd14_labels("EVA02_Large")[0])
    found = [t for t in tags if t in names]
    cols = [names.index(t) for t in found]
    return np.asarray(z["weights"])[:, cols].astype(np.float32), np.asarray(z["bias"])[cols].astype(np.float32), found


def tag_logits(X: np.ndarray, head=None) -> np.ndarray:
    W, b, _ = head or tag_head()
    return X.astype(np.float32) @ W + b


def main() -> None:
    out = C.OUT / "loli_v3" / "tags.parquet"
    W, b, found = tag_head()
    missing = sorted(set(TAGS) - set(found))
    ix = F.index("wd_eva02_mps")
    parts, probs = [], []
    for s in sorted(ix["shard"].unique().to_list()):
        part = ix.filter(pl.col("shard") == s).sort("row")
        E = np.load(C.OUT / "emb" / "wd_eva02_mps" / f"emb_{s:04d}.npy", mmap_mode="r")
        X = np.asarray(E[part["row"].to_numpy()], dtype=np.float32)
        probs.append(1 / (1 + np.exp(-(X @ W + b))))
        parts.append(part.select(["image_id", "character_id", "kind", "source"]))
    P = np.vstack(probs)
    df = pl.concat(parts).with_columns([pl.Series(t, P[:, j], dtype=pl.Float32) for j, t in enumerate(found)])
    df.write_parquet(out)
    C.log("tags.parquet: %d images x %d tags; tags the tagger does not know: %s", df.height, len(found), missing or "none")


if __name__ == "__main__":
    main()
