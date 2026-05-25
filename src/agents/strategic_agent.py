"""Strategic Recommendation Agent — synthesizes search results into actionable Kaggle advice."""
from __future__ import annotations

import logging
import re

from src.claude_code import call_claude
from src.models import RecommendationResult, SearchResult
from .orchestrator import ResearchOrchestrator

logger = logging.getLogger(__name__)

_STRATEGIC_SYSTEM = (
    "You are an expert Kaggle ML competition strategist. "
    "Given a problem description and a set of relevant research papers, "
    "provide a structured response with three clearly labelled sections:\n\n"
    "1. STRATEGIC RECOMMENDATION\n"
    "   A high-level strategy tailored to the competition problem.\n\n"
    "2. METHODS TO TRY\n"
    "   A numbered list of concrete techniques or algorithms drawn from the papers.\n"
    "   Each item must be a short method name or technique.\n\n"
    "3. REASONING\n"
    "   A brief explanation of why these methods are appropriate for the given problem.\n\n"
    "Use exactly those section headers."
)


class StrategicAgent:
    """Synthesizes enriched search results into strategic Kaggle competition recommendations."""

    def __init__(self, orchestrator: ResearchOrchestrator) -> None:
        self._orchestrator = orchestrator

    async def generate_recommendation(self, rec: RecommendationResult) -> RecommendationResult:
        rec.results = await self._orchestrator.enrich_results(rec.results)

        full_response = await self.suggest_for_problem(
            problem_description=rec.query.raw_query,
            results=rec.results,
        )

        rec.strategic_recommendation = _extract_section(full_response, "STRATEGIC RECOMMENDATION")
        rec.suggested_methods = _extract_methods(full_response)
        rec.reasoning = _extract_section(full_response, "REASONING")

        return rec

    async def suggest_for_problem(self, problem_description: str, results: list[SearchResult]) -> str:
        results = await self._orchestrator.enrich_results(results)
        papers_block = _format_papers(results[:5])

        user_content = f"PROBLEM:\n{problem_description}\n\nRELEVANT PAPERS:\n{papers_block}"
        try:
            return await call_claude(user_content, system=_STRATEGIC_SYSTEM)
        except Exception:
            logger.exception("suggest_for_problem failed.")
            return ""


def _format_papers(results: list[SearchResult]) -> str:
    lines: list[str] = []
    for i, result in enumerate(results, start=1):
        p = result.paper
        lines.append(f"Paper {i}: {p.title}")
        if p.what_it_solves:
            lines.append(f"  What it solves: {p.what_it_solves}")
        if p.cross_domain_applications:
            lines.append(f"  Kaggle relevance: {p.cross_domain_applications}")
        lines.append("")
    return "\n".join(lines).strip()


def _split_sections(text: str) -> dict[str, str]:
    """Split Claude's response into sections keyed by their ALL CAPS header.

    Handles both bare headers ("STRATEGIC RECOMMENDATION") and numbered ones
    ("1. STRATEGIC RECOMMENDATION"). Numbered list items inside a section
    (e.g. "1. WHSBoost") are NOT treated as headers because they contain
    mixed-case words.
    """
    # Match lines that are entirely: optional "N. " or "## " prefix + ALL CAPS words/spaces
    header_re = re.compile(r"^(?:\d+[\.\)]\s+|#+\s+)?([A-Z][A-Z\s]{2,})\s*$", re.MULTILINE)
    sections: dict[str, str] = {}
    matches = list(header_re.finditer(text))
    for i, m in enumerate(matches):
        key = m.group(1).strip()
        content_start = m.end()
        content_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[key] = text[content_start:content_end].strip()
    return sections


def _extract_section(text: str, header: str) -> str:
    sections = _split_sections(text)
    if header in sections:
        return sections[header]
    # Partial match (e.g. caller passes "METHODS TO TRY", key is "METHODS TO TRY")
    for key, val in sections.items():
        if header in key or key in header:
            return val
    return ""


def _extract_methods(text: str) -> list[str]:
    section = _extract_section(text, "METHODS TO TRY")
    if not section:
        return []

    methods: list[str] = []
    for line in section.splitlines():
        line = line.strip()
        match = re.match(r"^(?:\d+[\.\)]\s+|[-*]\s+)(.*)", line)
        if match and (method := match.group(1).strip()):
            methods.append(method)
    return methods
