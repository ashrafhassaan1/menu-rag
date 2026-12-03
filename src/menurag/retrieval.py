"""Hybrid recipe retrieval.

* Lexical: BM25 implemented on a precomputed scipy CSC matrix, so scoring a query only
  touches the columns of its terms (milliseconds on 165k docs, vs ~78 s in the notebook).
* Dense (optional): sentence-transformers embeddings in a FAISS inner-product index.
  Enabled automatically when the index files exist (see scripts/build_dense.py).
* Fusion: Reciprocal Rank Fusion, which needs no score normalisation or alpha tuning.
* Constraints: exclusion constraints are enforced as a HARD FILTER on rule-based diet tags,
  never as extra query words (BM25 would reward "cheese" for "avoid cheese").
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from .courses import label_titles
from .diet import violated_tags

_TOKEN = re.compile(r"[a-z]+")
_STOP = frozenset(
    "a an and the of or with for to in on at by from is are be as it its this that your my "
    "some any give me please recipe recipes dish dishes make want need suggest".split()
)


def _tok(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


def _stem(t: str) -> str:
    """Minimal plural stripper: tomatoes->tomato, berries->berry, noodles->noodle, dishes->dish."""
    if len(t) <= 3 or t.endswith("ss") or t.endswith("us"):
        return t
    if t.endswith("ies"):
        return t[:-3] + "y"
    if t.endswith(("oes", "ches", "shes", "sses", "xes", "zes")):
        return t[:-2]
    if t.endswith("s"):
        return t[:-1]
    return t


def analyze(text: str) -> list[str]:
    return [_stem(t) for t in _tok(text)]


@dataclass
class Hit:
    id: int
    score: float
    title: str
    ingredients: list[str]
    steps: list[str]
    tags: list[str]


class Retriever:
    def __init__(self, parquet_path: str | Path, dense_dir: str | Path | None = "data/dense",
                 k1: float = 1.5, b: float = 0.75):
        self.df = pd.read_parquet(parquet_path)
        self.n = len(self.df)
        self._tagsets = [frozenset(t) for t in self.df["tags"]]
        self._title_col = self.df.columns.get_loc("title")
        self.course_arr = label_titles(self.df["title"])

        self.vec = CountVectorizer(analyzer=analyze, min_df=2)
        tf = self.vec.fit_transform(self.df["index_text"]).tocsr().astype(np.float32)
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = float(doc_len.mean())
        df_t = np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log(1 + (self.n - df_t + 0.5) / (df_t + 0.5)).astype(np.float32)

        # precompute the BM25 term weight for every (doc, term) nonzero
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * doc_len[tf.row] / avgdl)
        w = (tf.data * (k1 + 1) / denom) * self.idf[tf.col]
        self.W = sp.csc_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape)
        self.vocab = self.vec.vocabulary_

        self.dense = None
        self.encoder = None
        if dense_dir and (Path(dense_dir) / "faiss.index").exists():
            self._load_dense(Path(dense_dir))

    # ------------------------------------------------------------------ dense
    def _load_dense(self, d: Path) -> None:
        import faiss
        from sentence_transformers import SentenceTransformer

        self.dense = faiss.read_index(str(d / "faiss.index"))
        self.encoder = SentenceTransformer((d / "model_name.txt").read_text().strip())

    # ---------------------------------------------------------------- scoring
    def bm25_scores(self, query: str) -> np.ndarray:
        cols = [self.vocab[t] for t in analyze(query) if t in self.vocab]
        if not cols:
            return np.zeros(self.n, dtype=np.float32)
        return np.asarray(self.W[:, cols].sum(axis=1)).ravel()

    def _allowed_mask(self, exclude_constraints: list[str], exclude_terms: list[str],
                      course: str | None = None) -> np.ndarray:
        bad = violated_tags(exclude_constraints)
        mask = np.ones(self.n, dtype=bool) if course is None else (self.course_arr == course)
        if bad:
            mask &= np.fromiter((not (ts & bad) for ts in self._tagsets), dtype=bool, count=self.n)
        for term in exclude_terms:  # free-form "avoid mushrooms" style exclusions
            stems = analyze(term)
            if not stems:
                continue
            cols = [self.vocab[s] for s in stems if s in self.vocab]
            if cols:
                has = np.asarray(self.W[:, cols].sum(axis=1)).ravel() > 0
                # ingredient lines only, not recipe title, to avoid dropping "Mushroom-free ..." etc.
                mask &= ~has
        return mask

    def search(self, query: str, k: int = 5, exclude_constraints: list[str] | None = None,
               exclude_terms: list[str] | None = None, course: str | None = None,
               pool: int = 200, rrf_k: int = 60) -> list[Hit]:
        exclude_constraints = exclude_constraints or []
        exclude_terms = exclude_terms or []
        mask = self._allowed_mask(exclude_constraints, exclude_terms, course)

        lex = self.bm25_scores(query)
        lex = np.where(mask, lex, -np.inf)
        lex_top = np.argpartition(-lex, min(pool, self.n - 1))[:pool]
        lex_top = lex_top[np.argsort(-lex[lex_top])]
        lex_top = [i for i in lex_top if np.isfinite(lex[i]) and lex[i] > 0]

        fused: dict[int, float] = {}
        for rank, i in enumerate(lex_top):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf_k + rank + 1)

        if self.dense is not None:
            q = self.encoder.encode([query], normalize_embeddings=True).astype(np.float32)
            _, idx = self.dense.search(q, pool * 3)  # over-fetch, then drop filtered docs
            rank = 0
            for i in idx[0]:
                if i >= 0 and mask[i]:
                    fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf_k + rank + 1)
                    rank += 1
                    if rank >= pool:
                        break

        ranked = sorted(fused.items(), key=lambda kv: -kv[1])
        top, seen = [], set()
        for i, s in ranked:  # diversity: at most one hit per normalised title
            key = re.sub(r"[^a-z]+", " ", self.df.iat[i, self._title_col].lower()).strip()
            if key in seen:
                continue
            seen.add(key)
            top.append((i, s))
            if len(top) >= k:
                break
        out = []
        for i, s in top:
            r = self.df.iloc[i]
            out.append(Hit(int(r["id"]), float(s), r["title"], list(r["ingredients"]),
                           list(r["steps"]), list(r["tags"])))
        return out
