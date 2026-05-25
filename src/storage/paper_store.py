"""SQLite metadata store for research papers (async, SQLAlchemy 2.0 + aiosqlite)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.config import settings
from src.models import Paper

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS papers (
    arxiv_id                TEXT PRIMARY KEY,
    title                   TEXT NOT NULL DEFAULT '',
    authors                 TEXT NOT NULL DEFAULT '[]',
    abstract                TEXT NOT NULL DEFAULT '',
    summary                 TEXT NOT NULL DEFAULT '',
    keywords                TEXT NOT NULL DEFAULT '[]',
    domain                  TEXT NOT NULL DEFAULT '',
    what_it_solves          TEXT NOT NULL DEFAULT '',
    cross_domain_applications TEXT NOT NULL DEFAULT '',
    published               TEXT NOT NULL DEFAULT '',
    url                     TEXT NOT NULL DEFAULT '',
    embedding               TEXT NOT NULL DEFAULT ''
)
"""

_UPSERT_SQL = """
INSERT OR REPLACE INTO papers
    (arxiv_id, title, authors, abstract, summary, keywords, domain,
     what_it_solves, cross_domain_applications, published, url, embedding)
VALUES
    (:arxiv_id, :title, :authors, :abstract, :summary, :keywords, :domain,
     :what_it_solves, :cross_domain_applications, :published, :url, :embedding)
"""


def _row_to_paper(row) -> Paper:
    published: datetime | None = None
    raw = row.published or ""
    if raw:
        try:
            published = datetime.fromisoformat(raw)
        except ValueError:
            published = None

    return Paper(
        arxiv_id=row.arxiv_id,
        title=row.title,
        authors=json.loads(row.authors or "[]"),
        abstract=row.abstract,
        summary=row.summary,
        keywords=json.loads(row.keywords or "[]"),
        domain=row.domain,
        what_it_solves=row.what_it_solves,
        cross_domain_applications=row.cross_domain_applications,
        published=published,
        url=row.url,
    )


def _paper_to_params(paper: Paper) -> dict:
    return {
        "arxiv_id": paper.arxiv_id,
        "title": paper.title,
        "authors": json.dumps(paper.authors),
        "abstract": paper.abstract,
        "summary": paper.summary,
        "keywords": json.dumps(paper.keywords),
        "domain": paper.domain,
        "what_it_solves": paper.what_it_solves,
        "cross_domain_applications": paper.cross_domain_applications,
        "published": paper.published.isoformat() if paper.published else "",
        "url": paper.url,
        "embedding": "",
    }


class PaperStore:
    def __init__(self, db_path: str = settings.db_path) -> None:
        resolved = Path(db_path).resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self._engine = create_async_engine(
            f"sqlite+aiosqlite:///{resolved}",
            echo=False,
        )
        self._session_factory = async_sessionmaker(
            self._engine, expire_on_commit=False, class_=AsyncSession
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def init(self) -> None:
        """Create the papers table if it does not already exist."""
        async with self._engine.begin() as conn:
            await conn.execute(text(_CREATE_TABLE_SQL))

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    async def upsert(self, paper: Paper) -> None:
        """Insert or replace a paper record."""
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(text(_UPSERT_SQL), _paper_to_params(paper))

    async def get(self, arxiv_id: str) -> Paper | None:
        """Fetch a single paper by arxiv ID; returns None if not found."""
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    text("SELECT * FROM papers WHERE arxiv_id = :arxiv_id"),
                    {"arxiv_id": arxiv_id},
                )
            ).fetchone()

        if row is None:
            return None
        return _row_to_paper(row)

    async def list_all(self, limit: int = 1000) -> list[Paper]:
        """Return up to *limit* papers ordered by rowid."""
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    text("SELECT * FROM papers ORDER BY rowid LIMIT :limit"),
                    {"limit": limit},
                )
            ).fetchall()

        return [_row_to_paper(r) for r in rows]

    async def search_by_keyword(self, keyword: str) -> list[Paper]:
        """Case-insensitive LIKE search across title, abstract, and keywords columns."""
        pattern = f"%{keyword}%"
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    text(
                        "SELECT * FROM papers "
                        "WHERE title LIKE :pattern "
                        "   OR abstract LIKE :pattern "
                        "   OR keywords LIKE :pattern"
                    ),
                    {"pattern": pattern},
                )
            ).fetchall()

        return [_row_to_paper(r) for r in rows]

    async def count(self) -> int:
        """Return total number of stored papers."""
        async with self._session_factory() as session:
            result = await session.execute(text("SELECT COUNT(*) FROM papers"))
            return result.scalar_one()

    async def delete(self, arxiv_id: str) -> None:
        """Delete a paper by arxiv ID."""
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(
                    text("DELETE FROM papers WHERE arxiv_id = :arxiv_id"),
                    {"arxiv_id": arxiv_id},
                )
