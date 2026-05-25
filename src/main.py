"""CLI entrypoint for the Kaggle RAG system."""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.config import settings
from src.models import IngestionJob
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

app = typer.Typer(name="kaggle-rag", help="Multi-agent RAG system for Kaggle research.")
console = Console()


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Start the RAG API server."""
    console.print(f"[bold green]Starting Kaggle RAG API on http://{host}:{port}[/]")
    uvicorn.run("src.api.server:app", host=host, port=port, reload=False, log_level="info")


async def _run_ingest(domains: list[str], keywords: list[str], max_papers: int) -> None:
    console.print("[bold cyan]Initialising components...[/]")

    paper_store = PaperStore(db_path=settings.db_path)
    await paper_store.init()

    vector_db = VectorDB(path=settings.chroma_path)
    embedder = Embedder(model_name=settings.embedding_model)
    bm25_index = BM25Index(index_path=settings.bm25_index_path)

    arxiv_client = ArxivClient()
    paper_processor = PaperProcessor()
    topics_agent = TopicsAgent(arxiv_client=arxiv_client, processor=paper_processor)

    job = IngestionJob(
        job_id="cli-ingest",
        domains=domains,
        keywords=keywords,
        max_papers=max_papers,
        status="pending",
    )

    console.print(f"[bold]Running ingestion[/] — domains: {domains}, keywords: {keywords}, max: {max_papers}")

    with console.status("[yellow]Fetching and enriching papers from arXiv...[/]"):
        papers = await topics_agent.run_ingestion_job(job)

    console.print(f"[green]Fetched {len(papers)} unique papers.[/]")

    if papers:
        with console.status("[yellow]Embedding papers...[/]"):
            papers = embedder.embed_papers(papers)

        with console.status("[yellow]Storing papers...[/]"):
            vector_db.upsert_papers(papers)
            for paper in papers:
                await paper_store.upsert(paper)

        with console.status("[yellow]Building BM25 index...[/]"):
            all_papers = await paper_store.list_all(limit=100_000)
            bm25_index.build(all_papers)
            bm25_index.save()

        console.print(f"[green]BM25 index built over {bm25_index.size()} documents.[/]")

    total = await paper_store.count()
    console.print(Panel(
        f"[bold green]Ingestion complete![/]\n"
        f"Papers this run: [bold]{len(papers)}[/]\n"
        f"Total in store: [bold]{total}[/]",
        title="Done",
        border_style="green",
    ))


@app.command()
def ingest(
    domains: Optional[list[str]] = typer.Option(None, "--domain", "-d", help="arXiv domain (e.g. cs.LG)"),
    keywords: Optional[list[str]] = typer.Option(None, "--keyword", "-k", help="Search keyword"),
    max_papers: int = typer.Option(50, "--max", help="Max papers to ingest"),
) -> None:
    """Ingest papers from arXiv into the local database."""
    resolved_domains = domains or settings.default_domains
    resolved_keywords = keywords or []

    if not resolved_keywords:
        console.print("[red]Error:[/] At least one --keyword is required.")
        raise typer.Exit(code=1)

    asyncio.run(_run_ingest(resolved_domains, resolved_keywords, max_papers))


async def _run_query(raw_query: str, domain: str) -> None:
    console.print(f"[bold cyan]Processing query:[/] {raw_query}")

    paper_store = PaperStore(db_path=settings.db_path)
    await paper_store.init()

    vector_db = VectorDB(path=settings.chroma_path)
    embedder = Embedder(model_name=settings.embedding_model)
    bm25_index = BM25Index(index_path=settings.bm25_index_path)

    if not bm25_index.load():
        console.print("[yellow]Warning:[/] BM25 index not found — run [bold]ingest[/] first.")

    hybrid_search = HybridSearch(vector_db=vector_db, bm25_index=bm25_index, embedder=embedder)

    arxiv_client = ArxivClient()
    control_llm = ControlLLM()
    orchestrator = ResearchOrchestrator(
        arxiv_client=arxiv_client,
        control_llm=control_llm,
        paper_store=paper_store,
    )
    query_agent = QueryAgent(hybrid_search=hybrid_search)
    strategic_agent = StrategicAgent(orchestrator=orchestrator)

    with console.status("[yellow]Running hybrid search and query reformulation...[/]"):
        user_query = await query_agent.process_query(raw_query=raw_query, domain=domain)

    with console.status("[yellow]Generating strategic recommendation...[/]"):
        result = await strategic_agent.generate_recommendation(user_query)

    if result.strategic_recommendation:
        console.print(Panel(
            Markdown(result.strategic_recommendation),
            title="[bold blue]Strategic Recommendation[/]",
            border_style="blue",
            padding=(1, 2),
        ))

    if result.results:
        table = Table(title="Top Papers", show_lines=True, expand=True)
        table.add_column("Title", style="white", ratio=6)
        table.add_column("arXiv ID", style="cyan", ratio=2)
        table.add_column("Score", style="magenta", justify="right", ratio=1)
        for sr in result.results:
            table.add_row(sr.paper.title, sr.paper.arxiv_id, f"{sr.hybrid_score:.4f}")
        console.print(table)

    if result.suggested_methods:
        console.print("\n[bold green]Suggested Methods:[/]")
        for method in result.suggested_methods:
            console.print(f"  • {method}")

    if result.reasoning:
        console.print(Panel(
            Markdown(result.reasoning),
            title="[bold]Reasoning[/]",
            border_style="dim",
            padding=(1, 2),
        ))


@app.command()
def query(
    q: str = typer.Argument(..., help="Your Kaggle problem question"),
    domain: str = typer.Option("", "--domain", "-d", help="Optional domain filter"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Print full prompts and LLM responses"),
) -> None:
    """Ask a question and get research-backed recommendations."""
    if verbose:
        import src.claude_code as _cc
        _cc.VERBOSE = True
    asyncio.run(_run_query(raw_query=q, domain=domain))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    app()
