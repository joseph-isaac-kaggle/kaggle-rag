"""Hybrid dense + sparse retrieval via Reciprocal Rank Fusion."""
from __future__ import annotations

from src.config import settings
from src.models import Paper, SearchResult
from src.storage.vector_db import VectorDB
from src.retrieval.bm25 import BM25Index
from src.retrieval.embedder import Embedder


class HybridSearch:
    """Combines ChromaDB dense retrieval with BM25 sparse retrieval using RRF."""

    def __init__(self, vector_db: VectorDB, bm25_index: BM25Index, embedder: Embedder) -> None:
        self._vector_db = vector_db
        self._bm25 = bm25_index
        self._embedder = embedder

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search(self, query: str, n_results: int = settings.top_k_final) -> list[SearchResult]:
        """Run hybrid search and return the top *n_results* SearchResults."""
        query_embedding = self._embedder.embed_one(query)

        dense_results: list[tuple[Paper, float]] = []
        if query_embedding:
            dense_results = self._vector_db.query(
                embedding=query_embedding,
                n_results=settings.top_k_dense,
            )

        sparse_results: list[tuple[str, float]] = self._bm25.search(
            query=query,
            n=settings.top_k_sparse,
        )

        fused = self._reciprocal_rank_fusion(dense_results, sparse_results)
        return fused[:n_results]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[tuple[Paper, float]],
        sparse_results: list[tuple[str, float]],
        k: int = 60,
    ) -> list[SearchResult]:
        """Merge dense and sparse results using the classic RRF formula.

        For each ranked list the contribution of rank *r* (0-based) is
            1 / (k + r + 1)
        Scores are summed across lists; results are sorted descending.
        """
        # arxiv_id -> accumulated RRF score
        rrf_scores: dict[str, float] = {}

        # arxiv_id -> individual scores for SearchResult fields
        dense_score_map: dict[str, float] = {}
        sparse_score_map: dict[str, float] = {}

        # arxiv_id -> Paper (we prefer the Paper from dense results as it
        # carries the full object reconstructed from ChromaDB)
        paper_map: dict[str, Paper] = {}

        # Process dense list
        for rank, (paper, score) in enumerate(dense_results):
            aid = paper.arxiv_id
            rrf_scores[aid] = rrf_scores.get(aid, 0.0) + 1.0 / (k + rank + 1)
            dense_score_map[aid] = score
            paper_map[aid] = paper

        # Process sparse list
        for rank, (arxiv_id, score) in enumerate(sparse_results):
            rrf_scores[arxiv_id] = rrf_scores.get(arxiv_id, 0.0) + 1.0 / (k + rank + 1)
            sparse_score_map[arxiv_id] = score
            # Keep paper from dense if already present; otherwise we only have the id
            # (the caller / query_agent can hydrate via VectorDB.get_by_id if needed)
            if arxiv_id not in paper_map:
                hydrated = self._vector_db.get_by_id(arxiv_id)
                if hydrated is not None:
                    paper_map[arxiv_id] = hydrated

        # Build and sort results
        results: list[SearchResult] = []
        for aid, hybrid_score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
            paper = paper_map.get(aid)
            if paper is None:
                continue  # skip if we could not reconstruct the paper
            results.append(
                SearchResult(
                    paper=paper,
                    dense_score=dense_score_map.get(aid, 0.0),
                    sparse_score=sparse_score_map.get(aid, 0.0),
                    hybrid_score=hybrid_score,
                )
            )

        return results
