"""Vector index over chunks: TF-IDF, optionally projected with LSA (TruncatedSVD)."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .schemas import Chunk


class VectorIndex:
    def __init__(self, method: str = "lsa", n_components: int = 96, seed: int = 0):
        if method not in {"lsa", "tfidf"}:
            raise ValueError("method must be 'lsa' or 'tfidf'")
        self.method = method
        self.n_components = n_components
        self.seed = seed
        self.chunks: list[Chunk] = []
        self._vec: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._matrix: np.ndarray | None = None

    def fit(self, chunks: list[Chunk]) -> VectorIndex:
        self.chunks = list(chunks)
        self._vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=1)
        X = self._vec.fit_transform([c.embed_text for c in self.chunks])
        if self.method == "lsa":
            k = max(2, min(self.n_components, X.shape[0] - 1, X.shape[1] - 1))
            self._svd = TruncatedSVD(n_components=k, random_state=self.seed)
            X = self._svd.fit_transform(X)
        else:
            X = X.toarray()
        self._matrix = normalize(X)
        return self

    def embed(self, text: str) -> np.ndarray:
        if self._vec is None:
            raise RuntimeError("index is empty; call fit() first")
        q = self._vec.transform([text])
        q = self._svd.transform(q) if self._svd is not None else q.toarray()
        return normalize(q)[0]

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        scores = self._matrix @ self.embed(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]
