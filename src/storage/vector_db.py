"""ChromaDB vector store for research papers."""
from __future__ import annotations

import json
from datetime import datetime

import chromadb

from src.config import settings
from src.models import Paper


class VectorDB:
    def __init__(self, path: str = settings.chroma_path) -> None:
        self._client = chromadb.PersistentClient(path=path)
        self._collection = self._client.get_or_create_collection(
            name="research_papers",
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _paper_to_metadata(paper: Paper) -> dict:
        return {
            "arxiv_id": paper.arxiv_id,
            "title": paper.title,
            "authors": json.dumps(paper.authors),
            "domain": paper.domain,
            "keywords": json.dumps(paper.keywords),
            "what_it_solves": paper.what_it_solves,
            "cross_domain_applications": paper.cross_domain_applications,
            "url": paper.url,
            "published": paper.published.isoformat() if paper.published else "",
        }

    @staticmethod
    def _metadata_to_paper(meta: dict, abstract: str = "", summary: str = "") -> Paper:
        published: datetime | None = None
        raw_published = meta.get("published", "")
        if raw_published:
            try:
                published = datetime.fromisoformat(raw_published)
            except ValueError:
                published = None

        # The document stored is abstract + "\n\n" + summary; we keep abstract
        # as the full document text when reconstructing.
        return Paper(
            arxiv_id=meta.get("arxiv_id", ""),
            title=meta.get("title", ""),
            authors=json.loads(meta.get("authors", "[]")),
            abstract=abstract,
            summary=summary,
            keywords=json.loads(meta.get("keywords", "[]")),
            domain=meta.get("domain", ""),
            what_it_solves=meta.get("what_it_solves", ""),
            cross_domain_applications=meta.get("cross_domain_applications", ""),
            published=published,
            url=meta.get("url", ""),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def upsert_papers(self, papers: list[Paper]) -> None:
        """Insert or update papers in the collection."""
        if not papers:
            return

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []
        embeddings: list[list[float]] = []

        for paper in papers:
            ids.append(paper.arxiv_id)
            documents.append(f"{paper.abstract}\n\n{paper.summary}")
            metadatas.append(self._paper_to_metadata(paper))
            embeddings.append(paper.embedding)

        self._collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def query(
        self, embedding: list[float], n_results: int = 10
    ) -> list[tuple[Paper, float]]:
        """Return top-n papers with similarity scores (1 - cosine distance)."""
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=n_results,
            include=["metadatas", "documents", "distances"],
        )

        papers_scores: list[tuple[Paper, float]] = []
        metadatas_list = result.get("metadatas") or []
        documents_list = result.get("documents") or []
        distances_list = result.get("distances") or []

        if not metadatas_list:
            return papers_scores

        for meta, doc, dist in zip(
            metadatas_list[0], documents_list[0], distances_list[0]
        ):
            # Split stored document back into abstract / summary
            parts = (doc or "").split("\n\n", 1)
            abstract = parts[0] if parts else ""
            summary = parts[1] if len(parts) > 1 else ""

            paper = self._metadata_to_paper(meta, abstract=abstract, summary=summary)
            similarity = 1.0 - float(dist)
            papers_scores.append((paper, similarity))

        return papers_scores

    def get_by_id(self, arxiv_id: str) -> Paper | None:
        """Retrieve a single paper by its arxiv ID."""
        result = self._collection.get(
            ids=[arxiv_id],
            include=["metadatas", "documents"],
        )

        metadatas_list = result.get("metadatas") or []
        documents_list = result.get("documents") or []

        if not metadatas_list:
            return None

        meta = metadatas_list[0]
        doc = documents_list[0] if documents_list else ""

        parts = (doc or "").split("\n\n", 1)
        abstract = parts[0] if parts else ""
        summary = parts[1] if len(parts) > 1 else ""

        return self._metadata_to_paper(meta, abstract=abstract, summary=summary)

    def count(self) -> int:
        """Return the total number of papers stored."""
        return self._collection.count()

    def delete(self, arxiv_id: str) -> None:
        """Delete a paper by its arxiv ID."""
        self._collection.delete(ids=[arxiv_id])
