"""Query pipeline as a LangGraph StateGraph.

    analyze_query -> {vector_retrieve | graph_traverse | both} -> fuse -> synthesize
                  -> verify_citations -> (graph_traverse with +1 hop, once) | answer

Every node records its wall-clock latency into `timings` (an append-only reducer), so query
responses expose a per-node latency breakdown, including the retry loop when it fires.
"""

from __future__ import annotations

import operator
import time
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .retrieval import (
    GraphOutput,
    VectorOutput,
    analyze,
    fuse_candidates,
    fuse_papers,
    graph_traverse,
    vector_retrieve,
)
from .schemas import QueryPlan, RetrievalResult, SynthesizedAnswer
from .synthesis import synthesize, verify_citations

if TYPE_CHECKING:
    from .engine import GraphRAGEngine


class QueryState(TypedDict, total=False):
    question: str
    mode: str  # requested: vector | graph | hybrid | auto
    route: str  # effective: vector | graph | hybrid
    top_k: int
    plan: QueryPlan
    seeds: list[str]
    hop_type: str
    max_hops: int
    retries: int
    vector: VectorOutput
    graph: GraphOutput
    retrieval: RetrievalResult
    support: dict[str, list[str]]
    coverage: dict[str, float]
    draft: SynthesizedAnswer
    verification: dict
    final: SynthesizedAnswer
    timings: Annotated[list[dict], operator.add]


def _timed(name: str, fn):
    def wrapper(state: QueryState) -> dict[str, Any]:
        start = time.perf_counter()
        update = fn(state)
        update["timings"] = [{"node": name, "ms": round((time.perf_counter() - start) * 1000, 3)}]
        return update

    return wrapper


def route_after_analysis(state: QueryState) -> str | list[str]:
    route = state["route"]
    if route == "vector":
        return "vector_retrieve"
    if route == "graph":
        return "graph_traverse"
    return ["vector_retrieve", "graph_traverse"]  # hybrid: parallel fan-out


def make_verification_router(max_retries: int = 1):
    def route_after_verification(state: QueryState) -> str:
        v = state["verification"]
        if not v["ok"] and state["route"] != "vector" and state.get("retries", 0) < max_retries:
            return "graph_traverse"  # re-traverse with one more hop
        return "answer"

    return route_after_verification


route_after_verification = make_verification_router(1)


def effective_route(mode: str, hop_type: str) -> str:
    if mode == "auto":
        return "vector" if hop_type == "single" else "hybrid"
    return mode


def build_pipeline(engine: GraphRAGEngine, base_hops: int = 2, max_retries: int = 1, use_hints: bool = True):
    """`max_retries` / `use_hints` exist for ablations (fixed-depth traversal, untyped path ranking)."""

    def analyze_query(state: QueryState) -> dict:
        a = analyze(state["question"], engine.linker, engine.llm)
        if not use_hints:
            a.plan = a.plan.model_copy(update={"relation_hints": []})
        return {
            "plan": a.plan,
            "seeds": a.seeds,
            "hop_type": a.hop_type,
            "route": effective_route(state.get("mode", "hybrid"), a.hop_type),
            "max_hops": base_hops,
            "retries": 0,
        }

    def vector_node(state: QueryState) -> dict:
        return {
            "vector": vector_retrieve(state["question"], engine.index, engine.linker, state["plan"], state["seeds"], state.get("top_k", 5))
        }

    def graph_node(state: QueryState) -> dict:
        retrying = "verification" in state
        hops = state["max_hops"] + (1 if retrying else 0)
        update: dict = {"graph": graph_traverse(engine.graph, state["plan"], state["seeds"], max_hops=hops), "max_hops": hops}
        if retrying:
            update["retries"] = state.get("retries", 0) + 1
        return update

    def fuse(state: QueryState) -> dict:
        route = state["route"]
        vec, gr = state.get("vector") or VectorOutput(), state.get("graph") or GraphOutput()
        if route == "vector":
            papers, cands, support = [p for p, _ in vec.papers], vec.candidates, vec.support
        elif route == "graph":
            papers, cands, support = [p for p, _ in gr.papers], gr.candidates, gr.support
        else:
            papers = fuse_papers(gr.papers, vec.papers)
            cands = fuse_candidates(gr.candidates, vec.candidates)
            support = {
                n: gr.support.get(n, []) + [p for p in vec.support.get(n, []) if p not in gr.support.get(n, [])]
                for n in {c.name for c in cands}
            }
        retrieval = RetrievalResult(
            mode=route,
            plan=state["plan"],
            seeds=[engine.graph.nodes[s].name for s in state["seeds"]],
            papers=papers,
            chunks=vec.chunks if route != "graph" else [],
            paths=gr.paths if route != "vector" else [],
            candidates=cands[:10],
        )
        return {"retrieval": retrieval, "support": support, "coverage": gr.coverage if route != "vector" else {}}

    def synthesize_node(state: QueryState) -> dict:
        return {"draft": synthesize(state["question"], state["retrieval"], state["support"], engine.llm)}

    def verify_node(state: QueryState) -> dict:
        return {
            "verification": verify_citations(
                state["draft"], state["retrieval"], engine.graph, engine.papers, state["coverage"], state["support"]
            )
        }

    def answer_node(state: QueryState) -> dict:
        draft, v = state["draft"], state["verification"]
        final = draft.model_copy(update={"cited_papers": v["supported"]})
        if v["unsupported"]:
            final.reasoning += f" (dropped unsupported citations: {', '.join(v['unsupported'])})"
        return {"final": final}

    g = StateGraph(QueryState)
    g.add_node("analyze_query", _timed("analyze_query", analyze_query))
    g.add_node("vector_retrieve", _timed("vector_retrieve", vector_node))
    g.add_node("graph_traverse", _timed("graph_traverse", graph_node))
    g.add_node("fuse", _timed("fuse", fuse))
    g.add_node("synthesize", _timed("synthesize", synthesize_node))
    g.add_node("verify_citations", _timed("verify_citations", verify_node))
    g.add_node("answer", _timed("answer", answer_node))
    g.add_edge(START, "analyze_query")
    g.add_conditional_edges("analyze_query", route_after_analysis, ["vector_retrieve", "graph_traverse"])
    g.add_edge("vector_retrieve", "fuse")
    g.add_edge("graph_traverse", "fuse")
    g.add_edge("fuse", "synthesize")
    g.add_edge("synthesize", "verify_citations")
    g.add_conditional_edges(
        "verify_citations", make_verification_router(max_retries), {"graph_traverse": "graph_traverse", "answer": "answer"}
    )
    g.add_edge("answer", END)
    return g.compile()
