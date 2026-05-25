"""Paper classification LLM — enriches Paper objects with domain-specific metadata."""
from __future__ import annotations

import asyncio
import json
import logging

from src.claude_code import call_claude
from src.models import Paper

logger = logging.getLogger(__name__)

_CLASSIFY_SYSTEM = (
    "You are a machine-learning research analyst. "
    "Given a paper title and abstract, return ONLY a JSON object with exactly these keys:\n"
    '  "what_it_solves": a concise description of the core problem this paper addresses,\n'
    '  "cross_domain_applications": how the paper\'s methods could help in a Kaggle ML competition,\n'
    '  "domain": one of cs.LG | cs.AI | stat.ML | cs.CV | other.\n'
    "Return valid JSON and nothing else."
)


class ControlLLM:
    """Classifies papers via Claude Code CLI to fill what_it_solves, cross_domain_applications, domain."""

    def __init__(self) -> None:
        pass

    async def classify_paper(self, paper: Paper) -> Paper:
        user_content = f"Title: {paper.title}\n\nAbstract: {paper.abstract}"
        try:
            raw = await call_claude(user_content, system=_CLASSIFY_SYSTEM)

            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()

            parsed: dict = json.loads(raw)
            paper.what_it_solves = parsed.get("what_it_solves", "")
            paper.cross_domain_applications = parsed.get("cross_domain_applications", "")
            paper.domain = parsed.get("domain", "")
        except json.JSONDecodeError:
            logger.warning("JSON parse failed for paper %s; using empty strings.", paper.arxiv_id)
            paper.what_it_solves = ""
            paper.cross_domain_applications = ""
            paper.domain = ""
        except Exception:
            logger.exception("classify_paper failed for paper %s.", paper.arxiv_id)
            paper.what_it_solves = ""
            paper.cross_domain_applications = ""
            paper.domain = ""

        return paper

    async def classify_batch(self, papers: list[Paper], concurrency: int = 5) -> list[Paper]:
        semaphore = asyncio.Semaphore(concurrency)

        async def _bounded(paper: Paper) -> Paper:
            async with semaphore:
                return await self.classify_paper(paper)

        return list(await asyncio.gather(*[_bounded(p) for p in papers]))
