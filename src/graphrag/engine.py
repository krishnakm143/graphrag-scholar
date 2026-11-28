"""GraphRAGEngine: owns the corpus, knowledge graph, vector index and the query pipeline."""

from __future__ import annotations

import logging
import os
import time

from .communities import label_propagation, summarize_communities
from .corpus import chunk_corpus, load_papers, load_vocabulary
from .extraction import Gazetteer, LLMExtractor, RuleExtractor
from .graph import PropertyGraph
from .ingest import build_graph
from .llm import LLMClient
from .pipeline import build_pipeline
from .retrieval import EntityLinker
from .schemas import Chunk, ExtractionResult, Paper, QueryResponse
from .vector import VectorIndex

log = logging.getLogger(__name__)


class GraphRAGEngine:
    def __init__(
        self,
        llm: LLMClient | None = None,
        embedding: str | None = None,
        base_hops: int = 2,
        max_retries: int = 1,
        use_hints: bool = True,
        llm_ingest: bool | None = None,
    ):
        self.llm = llm or LLMClient()
        # LLM extraction is one call per chunk plus one per community: minutes of rate-limit waits on a free tier.
        # Off by default; queries (planning, synthesis) still use the LLM. GRAPHRAG_LLM_INGEST=1 turns it on.
        if llm_ingest is None:
            llm_ingest = os.getenv("GRAPHRAG_LLM_INGEST", "").lower() in {"1", "true", "yes"}
        self.ingest_llm = self.llm if llm_ingest else LLMClient(offline=True)
        self.embedding = embedding or os.getenv("GRAPHRAG_EMBEDDING", "lsa")
        self.base_hops = base_hops
        self.gazetteer = Gazetteer.from_vocabulary(load_vocabulary())
        self.rules = RuleExtractor(self.gazetteer)
        self.extractor = LLMExtractor(self.ingest_llm, self.rules, cache_dir=os.getenv("GRAPHRAG_CACHE_DIR"))
        self.papers: dict[str, Paper] = {}
        self.chunks: list[Chunk] = []
        self.extractions: dict[str, ExtractionResult] = {}
        self.graph = PropertyGraph()
        self.communities: list[dict] = []
        self.index = VectorIndex(method=self.embedding)
        self.linker = EntityLinker(self.graph)
        self.ingest_stats: dict = {}
        self.pipeline = build_pipeline(self, base_hops=base_hops, max_retries=max_retries, use_hints=use_hints)

    @classmethod
    def from_sample(cls, **kwargs) -> GraphRAGEngine:
        engine = cls(**kwargs)
        engine.ingest(load_papers())
        return engine

    # ------------------------------------------------------------- ingest
    def ingest(self, papers: list[Paper], append: bool = False) -> dict:
        start = time.perf_counter()
        merged = dict(self.papers) if append else {}
        for p in papers:
            merged[p.id] = p
        self.papers = merged
        corpus = list(self.papers.values())
        self.chunks = chunk_corpus(corpus)
        self.extractions = {c.id: self.extractor.extract(c) for c in self.chunks}
        self.extractor.flush()
        self.graph, resolution, report = build_graph(corpus, self.chunks, self.extractions)
        self.communities = summarize_communities(self.graph, label_propagation(self.graph), self.ingest_llm)
        self.index = VectorIndex(method=self.embedding).fit(self.chunks)
        self.linker = EntityLinker(self.graph)
        self.ingest_stats = {
            "papers": len(corpus),
            "chunks": len(self.chunks),
            "raw_relations": report.raw_relations,
            "dropped_relations": report.dropped_relations,
            "graph": self.graph.stats(),
            "communities": len(self.communities),
            "entity_merges": report.merges,
            "extractor": "llm" if not self.ingest_llm.offline else "rules",
            "llm_mode": self.llm.mode,
            "embedding": self.embedding,
            "seconds": round(time.perf_counter() - start, 3),
        }
        return self.ingest_stats

    # -------------------------------------------------------------- query
    def run(self, question: str, mode: str = "hybrid", top_k: int = 5) -> dict:
        """Invoke the LangGraph pipeline and return the raw final state."""
        if not self.papers:
            raise RuntimeError("no corpus ingested")
        return self.pipeline.invoke({"question": question, "mode": mode, "top_k": top_k, "timings": []})

    def query(self, question: str, mode: str = "hybrid", top_k: int = 5) -> QueryResponse:
        state = self.run(question, mode, top_k)
        final = state["final"]
        retrieval = state["retrieval"]
        retrieval.papers = retrieval.papers[: max(top_k, len(final.cited_papers))]
        retrieval.chunks = retrieval.chunks[:top_k]
        return QueryResponse(
            question=question,
            mode=mode,
            route=state["route"],
            hop_type=state["hop_type"],
            answer=final.answer,
            citations=final.cited_papers,
            reasoning=final.reasoning,
            llm_mode=self.llm.mode,
            verification=state["verification"],
            retries=state.get("retries", 0),
            timings_ms=state["timings"],
            retrieval=retrieval,
        )

    # -------------------------------------------------------------- graph
    def entity(self, name: str) -> dict | None:
        node = self.graph.find(name)
        return self.graph.entity_view(node) if node else None

    def export(self, include_papers: bool = True) -> dict:
        data = self.graph.to_json(include_papers=include_papers)
        data["communities"] = self.communities
        data["stats"] = self.graph.stats()
        return data

    def pipeline_mermaid(self) -> str:
        return self.pipeline.get_graph().draw_mermaid()
