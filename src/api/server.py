"""FastAPI server for the Kaggle RAG system."""
from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel

from src.config import settings
from src.models import IngestionJob, Paper, RecommendationResult
from src.ingestion.arxiv_client import ArxivClient
from src.ingestion.paper_processor import PaperProcessor
from src.ingestion.topics_agent import TopicsAgent
from src.storage.vector_db import VectorDB
from src.storage.paper_store import PaperStore
from src.retrieval.embedder import Embedder
from src.retrieval.bm25 import BM25Index
from src.retrieval.hybrid_search import HybridSearch
from src.retrieval.query_agent import QueryAgent
from src.agents.control_llm import ControlLLM
from src.agents.orchestrator import ResearchOrchestrator
from src.agents.strategic_agent import StrategicAgent

logger = logging.getLogger(__name__)


class IngestRequest(BaseModel):
    domains: list[str]
    keywords: list[str]
    max_papers: int = 50


class IngestResponse(BaseModel):
    job_id: str
    status: str


class QueryRequest(BaseModel):
    query: str
    domain: str = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    paper_store = PaperStore(db_path=settings.db_path)
    await paper_store.init()

    vector_db = VectorDB(path=settings.chroma_path)
    embedder = Embedder(model_name=settings.embedding_model)
    bm25_index = BM25Index(index_path=settings.bm25_index_path)
    bm25_index.load()

    hybrid_search = HybridSearch(vector_db=vector_db, bm25_index=bm25_index, embedder=embedder)

    arxiv_client = ArxivClient()
    control_llm = ControlLLM()
    paper_processor = PaperProcessor()
    topics_agent = TopicsAgent(arxiv_client=arxiv_client, processor=paper_processor)
    orchestrator = ResearchOrchestrator(
        arxiv_client=arxiv_client,
        control_llm=control_llm,
        paper_store=paper_store,
    )
    query_agent = QueryAgent(hybrid_search=hybrid_search)
    strategic_agent = StrategicAgent(orchestrator=orchestrator)

    app.state.paper_store = paper_store
    app.state.vector_db = vector_db
    app.state.embedder = embedder
    app.state.bm25_index = bm25_index
    app.state.hybrid_search = hybrid_search
    app.state.arxiv_client = arxiv_client
    app.state.paper_processor = paper_processor
    app.state.topics_agent = topics_agent
    app.state.orchestrator = orchestrator
    app.state.query_agent = query_agent
    app.state.strategic_agent = strategic_agent
    app.state.jobs: dict[str, IngestionJob] = {}

    yield


app = FastAPI(title="Kaggle RAG API", version="0.1.0", lifespan=lifespan)


def get_state(request: Request):
    return request.app.state


StateDep = Annotated[object, Depends(get_state)]


async def _run_ingestion_background(
    job: IngestionJob,
    topics_agent: TopicsAgent,
    embedder: Embedder,
    vector_db: VectorDB,
    paper_store: PaperStore,
    bm25_index: BM25Index,
) -> None:
    try:
        papers = await topics_agent.run_ingestion_job(job)

        if papers:
            papers = embedder.embed_papers(papers)
            vector_db.upsert_papers(papers)
            for paper in papers:
                await paper_store.upsert(paper)

            all_papers = await paper_store.list_all(limit=100_000)
            bm25_index.build(all_papers)
            bm25_index.save()

        job.status = "completed"
        job.papers_processed = len(papers)
        logger.info("Ingestion job %s completed: %d papers", job.job_id, len(papers))
    except Exception as exc:
        job.status = "failed"
        job.error = str(exc)
        logger.exception("Ingestion job %s failed: %s", job.job_id, exc)


@app.post("/ingest", response_model=IngestResponse)
async def ingest(body: IngestRequest, state: StateDep):
    job_id = str(uuid.uuid4())
    job = IngestionJob(
        job_id=job_id,
        domains=body.domains,
        keywords=body.keywords,
        max_papers=body.max_papers,
        status="pending",
    )
    state.jobs[job_id] = job

    asyncio.create_task(
        _run_ingestion_background(
            job=job,
            topics_agent=state.topics_agent,
            embedder=state.embedder,
            vector_db=state.vector_db,
            paper_store=state.paper_store,
            bm25_index=state.bm25_index,
        )
    )
    return IngestResponse(job_id=job_id, status=job.status)


@app.get("/ingest/{job_id}", response_model=IngestionJob)
async def get_ingest_job(job_id: str, state: StateDep):
    job = state.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


@app.post("/query", response_model=RecommendationResult)
async def query(body: QueryRequest, state: StateDep):
    user_query = await state.query_agent.process_query(raw_query=body.query, domain=body.domain)
    return await state.strategic_agent.generate_recommendation(user_query)


@app.get("/papers/{arxiv_id}", response_model=Paper)
async def get_paper(arxiv_id: str, state: StateDep):
    paper = await state.paper_store.get(arxiv_id)
    if paper is None:
        raise HTTPException(status_code=404, detail=f"Paper '{arxiv_id}' not found")
    return paper


@app.get("/papers", response_model=list[Paper])
async def list_papers(state: StateDep, keyword: str = "", limit: int = 50):
    if keyword:
        return (await state.paper_store.search_by_keyword(keyword))[:limit]
    return await state.paper_store.list_all(limit=limit)


@app.get("/health")
async def health(state: StateDep):
    return {"status": "ok", "papers_indexed": await state.paper_store.count()}
