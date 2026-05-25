"""Claude Code-powered query reformulation and retrieval orchestration agent."""
from __future__ import annotations

import json
import logging

from src.claude_code import call_claude
from src.models import RecommendationResult, SearchResult, UserQuery
from src.retrieval.hybrid_search import HybridSearch
from src.config import settings

logger = logging.getLogger(__name__)

_CLASSIFY_SYSTEM = (
    "You are a query classifier for a research paper recommendation system. "
    "Classify the user's query into exactly one of these categories: "
    "brainstorming, debugging, statistics, general. "
    "Respond with only the category name, nothing else."
)

_REFORMULATE_SYSTEM = (
    "You are an expert research assistant. Given a user query, generate 3 "
    "alternative reformulations phrased as academic/technical research paper "
    "search queries. The reformulations should be more precise and use domain "
    "terminology that would appear in paper titles and abstracts. "
    'Respond with a JSON array of 3 strings, e.g. ["query1", "query2", "query3"]. '
    "No explanation, only the JSON array."
)


class QueryAgent:
    """Reformulates queries via Claude Code CLI then orchestrates hybrid search."""

    def __init__(self, hybrid_search: HybridSearch) -> None:
        self._hybrid_search = hybrid_search

    async def process_query(self, raw_query: str, domain: str = "") -> RecommendationResult:
        query_type = await self._classify_query_type(raw_query)
        reformulations = await self._reformulate(raw_query, query_type)

        user_query = UserQuery(
            raw_query=raw_query,
            domain=domain,
            reformulated_queries=reformulations,
            query_type=query_type,
        )

        all_results: list[SearchResult] = []
        for q in reformulations:
            all_results.extend(self._hybrid_search.search(q))
        all_results.extend(self._hybrid_search.search(raw_query))

        best: dict[str, SearchResult] = {}
        for result in all_results:
            aid = result.paper.arxiv_id
            if aid not in best or result.hybrid_score > best[aid].hybrid_score:
                best[aid] = result

        top_results = sorted(best.values(), key=lambda r: r.hybrid_score, reverse=True)
        top_results = top_results[: settings.top_k_final]

        return RecommendationResult(query=user_query, results=top_results)

    async def _classify_query_type(self, query: str) -> str:
        try:
            raw = await call_claude(query, system=_CLASSIFY_SYSTEM)
            raw = raw.strip().lower()
            valid = {"brainstorming", "debugging", "statistics", "general"}
            return raw if raw in valid else "general"
        except Exception:
            logger.exception("query classification failed")
            return "general"

    async def _reformulate(self, query: str, query_type: str) -> list[str]:
        user_prompt = (
            f"Query type: {query_type}\n"
            f"User query: {query}\n\n"
            "Generate 3 reformulations as research paper search queries."
        )
        try:
            raw_text = await call_claude(user_prompt, system=_REFORMULATE_SYSTEM)
            reformulations: list[str] = json.loads(raw_text)
            if isinstance(reformulations, list) and all(isinstance(s, str) for s in reformulations):
                return reformulations[:3]
        except (json.JSONDecodeError, ValueError, Exception):
            logger.warning("reformulation failed, falling back to original query")
        return [query]
