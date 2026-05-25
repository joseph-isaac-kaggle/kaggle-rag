"""Local sentence-transformers embedder for research papers."""
from __future__ import annotations

from src.config import settings
from src.models import Paper


class Embedder:
    """Wraps a SentenceTransformer model with lazy loading and batch support."""

    def __init__(self, model_name: str = settings.embedding_model) -> None:
        self._model_name = model_name
        self._model = None  # loaded lazily on first use

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._model = SentenceTransformer(self._model_name)
        return self._model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts, returning a list of float vectors."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=settings.embedding_batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vectors]

    def embed_one(self, text: str) -> list[float]:
        """Embed a single text and return its float vector."""
        results = self.embed([text])
        return results[0] if results else []

    def embed_papers(self, papers: list[Paper]) -> list[Paper]:
        """Embed each paper (title + abstract + summary) and set paper.embedding in place."""
        if not papers:
            return papers

        texts = [
            f"{p.title} {p.abstract} {p.summary}".strip()
            for p in papers
        ]

        # Encode in batches defined by settings
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=settings.embedding_batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        for paper, vector in zip(papers, vectors):
            paper.embedding = vector.tolist()

        return papers
