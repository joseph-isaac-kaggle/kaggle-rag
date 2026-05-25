"""Research Agent Orchestrator — fetches full paper details and coordinates enrichment."""
from __future__ import annotations

import asyncio
import logging

from src.claude_code import call_claude
from src.ingestion.arxiv_client import ArxivClient
from src.models import Paper, SearchResult
from src.storage.paper_store import PaperStore
from .control_llm import ControlLLM

logger = logging.getLogger(__name__)

_RELEVANCE_SYSTEM = (
    "You are a concise ML research assistant. "
    "Given a paper title and abstract, respond with exactly one sentence explaining "
    "why this paper could be relevant to a researcher searching for ML solutions."
)

_ENRICH_CONCURRENCY = 3


class ResearchOrchestrator:
    """Coordinates retrieval enrichment: fills classification fields and relevance explanations."""

    def __init__(
        self,
        arxiv_client: ArxivClient,
        control_llm: ControlLLM,
        paper_store: PaperStore,
    ) -> None:
        self._arxiv = arxiv_client
        self._llm = control_llm
        self._store = paper_store

    async def enrich_results(self, results: list[SearchResult]) -> list[SearchResult]:
        semaphore = asyncio.Semaphore(_ENRICH_CONCURRENCY)

        async def _enrich_one(result: SearchResult) -> SearchResult:
            async with semaphore:
                paper = result.paper

                if not paper.what_it_solves:
                    stored = await self._store.get(paper.arxiv_id)
                    if stored and stored.what_it_solves:
                        result.paper = stored
                        paper = stored
                    else:
                        paper = await self._llm.classify_paper(paper)
                        result.paper = paper
                        await self._store.upsert(paper)

                if not result.relevance_explanation:
                    result.relevance_explanation = await self._generate_relevance(paper)

                return result

        return list(await asyncio.gather(*[_enrich_one(r) for r in results]))

    async def fetch_and_store_paper(self, arxiv_id: str) -> Paper | None:
        paper = await self._arxiv.fetch_by_id(arxiv_id)
        if paper is None:
            logger.warning("arXiv returned no result for ID %s.", arxiv_id)
            return None

        paper = await self._llm.classify_paper(paper)
        await self._store.upsert(paper)
        return paper

    async def _generate_relevance(self, paper: Paper) -> str:
        user_content = (
            f"Title: {paper.title}\n\n"
            f"Abstract: {paper.abstract}\n\n"
            f"What it solves: {paper.what_it_solves}"
        )
        try:
            return await call_claude(user_content, system=_RELEVANCE_SYSTEM)
        except Exception:
            logger.exception("relevance generation failed for paper %s.", paper.arxiv_id)
            return ""
