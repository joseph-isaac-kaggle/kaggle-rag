"""BM25 sparse retrieval with persistence via pickle."""
from __future__ import annotations

import os
import pickle
import re

from src.config import settings
from src.models import Paper


def _tokenize(text: str) -> list[str]:
    """Lowercase and split on whitespace and punctuation."""
    return re.split(r"[\s\W]+", text.lower())


class BM25Index:
    """BM25Okapi index over paper text with save/load support."""

    def __init__(self, index_path: str = settings.bm25_index_path) -> None:
        self._index_path = index_path
        self._bm25 = None          # rank_bm25.BM25Okapi instance
        self._id_map: list[str] = []  # index position -> arxiv_id

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self, papers: list[Paper]) -> None:
        """Build the BM25 index from a list of papers."""
        from rank_bm25 import BM25Okapi  # type: ignore

        self._id_map = []
        corpus: list[list[str]] = []

        for paper in papers:
            text = " ".join(
                filter(None, [
                    paper.title,
                    paper.abstract,
                    paper.summary,
                    " ".join(paper.keywords),
                ])
            )
            corpus.append(_tokenize(text))
            self._id_map.append(paper.arxiv_id)

        self._bm25 = BM25Okapi(corpus)

    def search(self, query: str, n: int = settings.top_k_sparse) -> list[tuple[str, float]]:
        """Return the top-n (arxiv_id, normalized_score) pairs for *query*."""
        if self._bm25 is None or not self._id_map:
            return []

        tokens = _tokenize(query)
        raw_scores = self._bm25.get_scores(tokens)

        max_score = float(max(raw_scores)) if len(raw_scores) > 0 else 0.0
        if max_score == 0.0:
            return []

        # Pair each score with its arxiv_id, normalise, then take top-n
        scored = [
            (self._id_map[i], float(raw_scores[i]) / max_score)
            for i in range(len(raw_scores))
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:n]

    def save(self) -> None:
        """Persist the index to disk."""
        os.makedirs(os.path.dirname(self._index_path) or ".", exist_ok=True)
        with open(self._index_path, "wb") as fh:
            pickle.dump({"bm25": self._bm25, "id_map": self._id_map}, fh)

    def load(self) -> bool:
        """Load the index from disk.  Returns True on success, False if not found."""
        if not os.path.exists(self._index_path):
            return False
        with open(self._index_path, "rb") as fh:
            data = pickle.load(fh)
        self._bm25 = data["bm25"]
        self._id_map = data["id_map"]
        return True

    def size(self) -> int:
        """Return the number of documents in the index."""
        return len(self._id_map)
