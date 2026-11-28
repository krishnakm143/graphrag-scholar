"""FastAPI service: ingest, query (vector / graph / hybrid / auto), graph browsing and export."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse

from . import __version__
from .corpus import load_papers
from .engine import GraphRAGEngine
from .schemas import IngestRequest, QueryRequest, QueryResponse

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"

_engine: GraphRAGEngine | None = None
_lock = threading.Lock()


def get_engine() -> GraphRAGEngine:
    global _engine
    with _lock:
        if _engine is None:
            _engine = GraphRAGEngine.from_sample()
        return _engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_engine()  # build the graph once at startup (about 1-3 s offline)
    yield


app = FastAPI(
    title="GraphRAG Scholar",
    version=__version__,
    description="Knowledge-graph RAG for multi-hop questions over research papers.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    e = get_engine()
    return {"status": "ok", "version": __version__, "llm_mode": e.llm.mode, "papers": len(e.papers), "graph": e.graph.stats()}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    e = get_engine()
    papers = req.papers if req.papers is not None else load_papers()
    if not papers and not req.append:
        raise HTTPException(status_code=422, detail="refusing to replace the corpus with zero papers")
    with _lock:
        stats = e.ingest(papers, append=req.append)
    return stats


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    return get_engine().query(req.question, mode=req.mode, top_k=req.top_k)


@app.get("/graph/entity/{name}")
def entity(name: str) -> dict:
    view = get_engine().entity(name)
    if view is None:
        raise HTTPException(status_code=404, detail=f"no entity matching '{name}'")
    return view


@app.get("/graph/export")
def export(include_papers: bool = True) -> dict:
    """Node-link JSON (d3-friendly) with community assignments and summaries."""
    return get_engine().export(include_papers=include_papers)


@app.get("/graph/communities")
def communities() -> list[dict]:
    return get_engine().communities


@app.get("/graph/cypher", response_class=PlainTextResponse)
def cypher() -> str:
    """Idempotent Cypher script for loading the graph into Neo4j."""
    return get_engine().graph.to_cypher()


@app.get("/graph/pipeline", response_class=PlainTextResponse)
def pipeline() -> str:
    """Mermaid diagram of the LangGraph query pipeline."""
    return get_engine().pipeline_mermaid()


@app.get("/", include_in_schema=False)
@app.get("/viz", include_in_schema=False)
def viz() -> FileResponse:
    return FileResponse(STATIC / "index.html", media_type="text/html")
