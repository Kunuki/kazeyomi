"""Refresh the text tables of a few characters after a bio correction in the DB, without a full 01/06 rerun.

A data correction (Kakashi's MAL bio was Sukeza's, fixed in the DB on 2026-11-10) only reaches the pipeline through
sentences.parquet / clauses.parquet; a staleness check on 2026-11-11 found his text evidence still built from the old text.
This script re-splits and re-embeds the given characters' current bios with the same splitters and embedder as
01_text_features.py and 06_polarity.py and patches, in place:
  sentences.parquet + sent_emb.npy, clauses.parquet + clause_emb.npy (old rows stay as dead rows with character_id -1 so no
  position moves, new rows are appended; both tables stay aligned with their embedding arrays), char_bio_anilist / char_bio_mal /
  char_bio_joined / char_sent_mean, char_has. 10_evidence_text.py must be re-run for these characters afterwards (--only-chars);
  its merge replaces all rows of a re-scored character. Also reports every character whose sentence table no longer matches the DB bio (--check).

usage: uv run python pipeline/07_refresh_texts.py --chars 1502[,...]   |   --check
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stale_characters(cids: list[int]) -> list[tuple[int, int, int, str]]:
    """(character_id, stale sentences, sentences, example) for characters whose stored sentences are not in their current bio."""
    s = pl.read_parquet(C.OUT / "sentences.parquet")
    b = C.bios(cids)
    norm = lambda t: re.sub(r"\s+", " ", t or "").strip()  # noqa: E731
    joined = {c: norm(" ".join((b.get(c) or {}).values())) for c in cids}
    out = []
    for (c,), grp in s.group_by("character_id"):
        if c not in joined:
            continue
        miss = [t for t in grp["text"].to_list() if len(t) > 40 and norm(t)[:60] not in joined[c]]
        if miss:
            out.append((int(c), len(miss), grp.height, miss[0][:80]))
    return sorted(out, key=lambda x: -x[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", default=None, help="comma-separated character_ids to refresh")
    ap.add_argument("--check", action="store_true", help="only list characters whose sentence table no longer matches the DB bio")
    a = ap.parse_args()
    cids = C.load_json("char_ids")
    pos = {c: i for i, c in enumerate(cids)}
    if a.check or not a.chars:
        st = stale_characters(cids)
        names = C.names([c for c, *_ in st])
        C.log("%d of %d characters have stale sentence tables: %s", len(st), len(cids), ", ".join(f"{names.get(c, c)} ({n}/{tot})" for c, n, tot, _ in st[:20]))
        return
    chars = [int(x) for x in a.chars.split(",") if int(x) in pos]
    t01, t06 = load_module("01_text_features"), load_module("06_polarity")
    import spacy

    nlp_s = spacy.blank("en")
    nlp_s.add_pipe("sentencizer")
    nlp_c = spacy.load("en_core_web_sm", disable=["ner"])
    b = C.bios(chars)
    model = C.embedder()
    # ---- sentences
    rows = []
    for c in chars:
        for src in ("anilist", "mal"):
            t = (b.get(c) or {}).get(src)
            if t:
                for i, s_ in enumerate(t01.split_sentences(nlp_s, t)):
                    rows.append((c, src, i, s_))
    sents = pl.read_parquet(C.OUT / "sentences.parquet")
    E_s = np.load(C.OUT / "sent_emb.npy")
    # old rows stay in place as dead rows (character_id -1, empty text) so that no other character's table positions move
    dead = sents["character_id"].is_in(chars)
    new_s = pl.DataFrame(rows, schema=sents.schema, orient="row")
    sents2 = pl.concat([sents.with_columns(pl.when(dead).then(-1).otherwise(pl.col("character_id")).alias("character_id"), pl.when(dead).then(pl.lit("")).otherwise(pl.col("text")).alias("text")), new_s])
    E_s2 = np.concatenate([E_s, C.encode(model, new_s["text"].to_list(), 64).astype(E_s.dtype)]) if new_s.height else E_s
    assert sents2.height == E_s2.shape[0]
    sents2.write_parquet(C.OUT / "sentences.parquet")
    np.save(C.OUT / "sent_emb.npy", E_s2)
    # ---- clauses
    crow = []
    for (c, src, si, _), doc in zip(rows, nlp_c.pipe([r[3] for r in rows], batch_size=64)):
        for ci, (ct, kind) in enumerate(t06.split_clauses(doc)):
            crow.append({"character_id": c, "source": src, "sent_idx": si, "clause_idx": ci, "text": ct, "negated": kind is not None and kind != "meta", "neg_kind": kind or ""})
    cl = pl.read_parquet(C.OUT / "clauses.parquet")
    E_c = np.load(C.OUT / "clause_emb.npy")
    deadc = cl["character_id"].is_in(chars)
    new_c = pl.DataFrame(crow, schema=cl.schema) if crow else cl.head(0)
    cl2 = pl.concat([cl.with_columns(pl.when(deadc).then(-1).otherwise(pl.col("character_id")).alias("character_id"), pl.when(deadc).then(pl.lit("")).otherwise(pl.col("text")).alias("text")), new_c])
    E_c2 = np.concatenate([E_c, C.encode(model, new_c["text"].to_list(), 64).astype(E_c.dtype)]) if new_c.height else E_c
    assert cl2.height == E_c2.shape[0]
    cl2.write_parquet(C.OUT / "clauses.parquet")
    np.save(C.OUT / "clause_emb.npy", E_c2)
    # ---- per-character bio embeddings (01)
    has = C.load_json("char_has")
    for name, src in (("char_bio_anilist", "anilist"), ("char_bio_mal", "mal")):
        A = C.load_array(name)
        for c in chars:
            t = (b.get(c) or {}).get(src)
            A[pos[c]] = C.encode(model, [t], 1)[0] if t else 0.0
            has[src][pos[c]] = 1 if t else 0
        C.save_array(name, A)
    J = C.load_array("char_bio_joined")
    M = C.load_array("char_sent_mean")
    owner = sents2["character_id"].to_numpy()
    for c in chars:
        joined = "\n\n".join(t for t in ((b.get(c) or {}).get("anilist"), (b.get(c) or {}).get("mal")) if t)
        J[pos[c]] = C.encode(model, [joined], 1)[0] if joined else 0.0
        idx = np.flatnonzero(owner == c)
        if len(idx):
            v = E_s2[idx].astype(np.float32).mean(0)
            M[pos[c]] = v / (np.linalg.norm(v) + 1e-9)
    C.save_array("char_bio_joined", J)
    C.save_array("char_sent_mean", M)
    C.save_json("char_has", has)
    names = C.names(chars)
    C.log("refreshed %s: %d sentences, %d clauses (tables now %d sentences / %d clauses); next: 10_evidence_text.py --only-chars %s",
          ", ".join(names.get(c, str(c)) for c in chars), new_s.height, new_c.height, sents2.height, cl2.height, ",".join(map(str, chars)))


if __name__ == "__main__":
    main()
