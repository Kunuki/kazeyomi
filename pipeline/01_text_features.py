"""Deterministic text features for the top-N characters (no LLM).

Saves under data/scratch/dere/:
  char_ids.json            ordered character ids (rank order, only characters with >=1 bio)
  char_bio_anilist.npy     bge embedding of the AniList bio (zeros when missing)
  char_bio_mal.npy         bge embedding of the MAL bio (zeros when missing)
  char_bio_joined.npy      bge embedding of both bios joined
  char_sent_mean.npy       mean of per-sentence embeddings (bag-of-sentences view)
  char_has.json            {"anilist": [0/1...], "mal": [0/1...]}
  char_structured.json     {"height_cm": [...], "gender_female": [...], "age": [...]} (NaN -> null)
  sentences.parquet        (character_id, source, sent_idx, text) for later naming / display
  sent_emb.npy             per-sentence embeddings aligned with sentences.parquet

Bios keep every content line (height, affiliation, ...). Only markup is stripped.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def split_sentences(nlp, text: str, max_sents: int = 60) -> list[str]:
    out: list[str] = []
    for para in re.split(r"\n+", text):
        para = para.strip()
        if not para:
            continue
        if len(para) < 200 and ":" in para[:40]:  # "Height: 178 cm" style facts: one sentence each
            out.append(para)
            continue
        for s in nlp(para).sents:
            s = s.text.strip()
            if len(s) >= 8:
                out.append(s)
    return out[:max_sents]


def bag_of_lemmas(texts: list[str], min_df: int = 5, max_df: float = 0.25) -> tuple[sp.csr_matrix, list[str]]:
    """TF-IDF over lemmatised content words (ADJ/NOUN/VERB/ADV, plus 1-2 word adjective-noun bigrams).

    Fully deterministic (spaCy en_core_web_sm). Proper nouns and numbers are dropped so names and dates do
    not dominate; everything else in the bio, including fact lines, stays.
    """
    import spacy
    from sklearn.feature_extraction.text import TfidfVectorizer

    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    keep = {"ADJ", "NOUN", "VERB", "ADV"}
    docs: list[str] = []
    for i, doc in enumerate(nlp.pipe(texts, batch_size=64)):
        toks = []
        prev = None
        for t in doc:
            if t.pos_ in keep and t.is_alpha and not t.is_stop and len(t.lemma_) > 2:
                lem = t.lemma_.lower()
                toks.append(lem)
                if prev is not None and prev[1] == "ADJ" and t.pos_ == "NOUN":
                    toks.append(f"{prev[0]}_{lem}")
                prev = (lem, t.pos_)
            else:
                prev = None
        docs.append(" ".join(toks))
        if (i + 1) % 2000 == 0:
            C.log("lemmatised %d/%d", i + 1, len(texts))
    vec = TfidfVectorizer(min_df=min_df, max_df=max_df, sublinear_tf=True, token_pattern=r"\S+", lowercase=False, norm="l2")
    X = vec.fit_transform(docs)
    return X.tocsr().astype(np.float32), list(vec.get_feature_names_out())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=C.TOP_N)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    import spacy

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")

    cids_all = C.top_characters(args.top)
    b = C.bios(cids_all)
    cids = [c for c in cids_all if c in b]
    C.log("%d of top %d characters have a bio", len(cids), args.top)

    model = C.embedder()
    dim = model.get_sentence_embedding_dimension()

    def embed_source(src: str) -> tuple[np.ndarray, list[int]]:
        texts, has = [], []
        for c in cids:
            t = b[c].get(src)
            has.append(1 if t else 0)
            texts.append(t or "")
        arr = np.zeros((len(cids), dim), dtype=np.float32)
        idx = [i for i, h in enumerate(has) if h]
        if idx:
            arr[idx] = C.encode(model, [texts[i] for i in idx], args.batch)
        return arr, has

    C.log("embedding AniList bios")
    a_emb, a_has = embed_source("anilist")
    C.log("embedding MAL bios")
    m_emb, m_has = embed_source("mal")
    C.log("embedding joined bios")
    joined = ["\n\n".join(t for t in (b[c].get("anilist"), b[c].get("mal")) if t) for c in cids]
    j_emb = C.encode(model, joined, args.batch)

    C.log("splitting sentences")
    rows = []
    for c in cids:
        for src in ("anilist", "mal"):
            t = b[c].get(src)
            if not t:
                continue
            for i, s in enumerate(split_sentences(nlp, t)):
                rows.append((c, src, i, s))
    sents = pl.DataFrame(rows, schema=["character_id", "source", "sent_idx", "text"], orient="row")
    C.log("embedding %d sentences", sents.height)
    s_emb = C.encode(model, sents["text"].to_list(), args.batch)
    sent_mean = np.zeros((len(cids), dim), dtype=np.float32)
    pos = {c: i for i, c in enumerate(cids)}
    owners = np.array([pos[c] for c in sents["character_id"].to_list()])
    np.add.at(sent_mean, owners, s_emb)
    counts = np.bincount(owners, minlength=len(cids)).astype(np.float32)[:, None]
    sent_mean = sent_mean / np.maximum(counts, 1)
    sent_mean /= np.linalg.norm(sent_mean, axis=1, keepdims=True) + 1e-9

    C.log("bag-of-lemmas matrix")
    bow, vocab = bag_of_lemmas(joined)
    sp.save_npz(C.OUT / "bow.npz", bow)
    C.save_json("bow_vocab", vocab)

    C.log("structured features")
    st = C.structured(cids)

    C.save_json("char_ids", cids)
    C.save_array("char_bio_anilist", a_emb)
    C.save_array("char_bio_mal", m_emb)
    C.save_array("char_bio_joined", j_emb)
    C.save_array("char_sent_mean", sent_mean)
    C.save_json("char_has", {"anilist": a_has, "mal": m_has})
    C.save_json("char_structured", {k: [None if np.isnan(x) else float(x) for x in v] for k, v in st.items()})
    sents.write_parquet(C.OUT / "sentences.parquet")
    C.save_array("sent_emb", s_emb)
    both = sum(1 for x, y in zip(a_has, m_has) if x and y)
    C.log("done: %d characters, %d with both bios, %d sentences, height known for %d",
          len(cids), both, sents.height, int(np.sum(~np.isnan(st["height_cm"]))))


if __name__ == "__main__":
    main()
