"""BM25 sparse index: built at ingest time, persisted alongside the SQLite index."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class BM25Index:
    """Wraps a BM25Okapi index plus the chunk-id ordering it was built on."""

    def __init__(self, chunk_ids: list[int], bm25: BM25Okapi):
        self.chunk_ids = chunk_ids
        self.bm25 = bm25

    @classmethod
    def build(cls, chunk_ids: list[int], texts: list[str]) -> "BM25Index":
        tokenized = [tokenize(t) for t in texts]
        # BM25Okapi chokes on a corpus where every document is empty; guard it.
        if not any(tokenized):
            tokenized = [["<empty>"] for _ in texts] or [["<empty>"]]
        bm25 = BM25Okapi(tokenized)
        return cls(chunk_ids=chunk_ids, bm25=bm25)

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if not self.chunk_ids:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.chunk_ids, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"chunk_ids": self.chunk_ids, "bm25": self.bm25}, f)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        with open(path, "rb") as f:
            data = pickle.load(f)
        return cls(chunk_ids=data["chunk_ids"], bm25=data["bm25"])
