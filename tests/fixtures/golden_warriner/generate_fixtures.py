"""Regenerate the golden-Warriner regression fixtures.

Run-once script — NOT collected by pytest. It builds a small, committable
artifact from the Warriner ratings in ``examples/data/`` and the public
``en-glove2024-dolma-2`` wordpack, and records a golden PLS result. The golden
is ssdiff's own output, not an outside reference: it guards against
unintended changes, and ``golden.json`` records the versions that made it. The committed test
(``tests/integration/test_golden_warriner.py``) then runs entirely from these
artifacts: no large embeddings, no spaCy, no network.

Lexical-norm setup: each "doc" is a single
English word, ``y`` = Warriner valence, ``use_full_doc=True`` (no lexicon).
Because the thin embedding is keyed on the exact rated words, the words are
committed as pre-tokenised 1-token docs and looked up directly — no
lemmatisation anywhere.

What it writes into this directory:
  - ``embedding.bin``  — ``N_DOCS`` rated words, the pack's GloVe-300 rows PCA'd
                         to ``DIM`` dims, L2-normalised (word2vec binary).
  - ``corpus.json``    — the words (1-token docs) + valence.
  - ``golden.json``    — frozen PLS result (R², counts, top words) and the
                         ssdiff, plskit and pack it came from.

Crucial invariant: the golden is generated from the embedding **reloaded from
``embedding.bin``** and the same 1-token documents — the exact artifacts the
test consumes — so there is zero generator-vs-test divergence.

Inputs:
  - examples/data/BRM-emot-submit.csv (Warriner et al., 2013; ``Word``, ``V.Mean.Sum``)
  - the ``en-glove2024-dolma-2`` wordpack, downloaded once into the wordpack cache

Run from the repository root:
    python tests/fixtures/golden_warriner/generate_fixtures.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from ssdiff import SSD, Embeddings

# --- Configuration ---------------------------------------------------------
N_DOCS = 6000                            # rated words to keep (seeded subsample)
DIM = 50                                 # PCA target dimensionality
SUBSAMPLE_SEED = 2137                    # fixed seed for the word subsample

K = 2                                    # pinned PLS components (deterministic)
N_SPLITS = 20                            # split_nb splits (p-value only; not asserted)
RANDOM_STATE = 42
N_WORDS = 20                             # top words per pole stored in golden

# --- Paths -----------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PACK = "en-glove2024-dolma-2"
RATINGS = os.path.join(REPO_ROOT, "examples", "data", "BRM-emot-submit.csv")

EMB_STEM = os.path.join(HERE, "embedding")      # → embedding.bin
CORPUS_JSON = os.path.join(HERE, "corpus.json")
GOLDEN_JSON = os.path.join(HERE, "golden.json")


def _pca_reduce(X: np.ndarray, dim: int) -> np.ndarray:
    """Center and project rows onto the top-``dim`` principal components."""
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:dim].T


def main() -> None:
    import plskit

    import ssdiff

    # 1. Rated words present in the source embedding (seeded subsample).
    src = Embeddings.load(PACK)
    df = pd.read_csv(RATINGS).rename(columns={"Word": "word", "V.Mean.Sum": "valence"})
    df["word"] = df["word"].astype(str).str.strip()
    df = df[df["word"].apply(lambda w: w in src)].drop_duplicates("word")
    if len(df) > N_DOCS:
        rng = np.random.default_rng(SUBSAMPLE_SEED)
        df = df.iloc[np.sort(rng.choice(len(df), size=N_DOCS, replace=False))]
    words = df["word"].tolist()
    y = df["valence"].to_numpy(dtype=float)
    print(f"[gen] {len(words)} rated words (of {src.vocab_size:,} in source)")

    # 2. Slice → PCA → L2-normalise → save as word2vec binary.
    reduced = _pca_reduce(np.stack([src[w] for w in words]).astype(float), DIM)
    reduced /= np.linalg.norm(reduced, axis=1, keepdims=True)
    emb = Embeddings(words, reduced.astype(np.float32))
    emb.l2_normalized = True
    emb.save(EMB_STEM, fmt="bin")

    # 3. Reload from disk — golden MUST come from the exact committed artifact.
    emb = Embeddings.load(EMB_STEM + ".bin")
    if not emb.l2_normalized:
        raise RuntimeError("reloaded embedding is not unit-norm; autodetect failed")

    # 4. Persist the corpus (each word is a 1-token doc).
    corpus_data = {
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "docs": [[w] for w in words],
        "y": y.tolist(),
    }
    with open(CORPUS_JSON, "w", encoding="utf-8") as f:
        json.dump(corpus_data, f, ensure_ascii=False)

    # 5. Fit and freeze the golden (from reloaded emb + 1-token docs).
    ssd = SSD([[w] for w in words], embeddings=emb, use_full_doc=True)
    res = ssd.fit_pls(y, k=K, n_splits=N_SPLITS, random_state=RANDOM_STATE)

    golden = {
        "k": K,
        "n_components": int(res.fit_info.n_components),
        "n_raw": int(res.stats.n_raw),
        "n_kept": int(res.stats.n_kept),
        "n_dropped": int(res.stats.n_dropped),
        "r2": float(res.stats.r2),
        "pos_words": [w.word for w in res.words.pos(N_WORDS)],
        "neg_words": [w.word for w in res.words.neg(N_WORDS)],
        "made_with": {"ssdiff": ssdiff.__version__, "plskit": plskit.__version__, "pack": PACK},
    }
    with open(GOLDEN_JSON, "w", encoding="utf-8") as f:
        json.dump(golden, f, ensure_ascii=False, indent=2)

    emb_mb = os.path.getsize(EMB_STEM + ".bin") / 1e6
    corpus_mb = os.path.getsize(CORPUS_JSON) / 1e6
    print(f"\n[gen] wrote embedding.bin ({emb_mb:.2f} MB), "
          f"corpus.json ({corpus_mb:.2f} MB), golden.json")
    print(f"[gen] r2={golden['r2']:.4f}  n_kept={golden['n_kept']}/{golden['n_raw']}")
    print(f"[gen] high-valence pos[:5]={golden['pos_words'][:5]}")
    print(f"[gen] low-valence  neg[:5]={golden['neg_words'][:5]}")


if __name__ == "__main__":
    main()
