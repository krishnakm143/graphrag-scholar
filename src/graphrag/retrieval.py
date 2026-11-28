"""Retrieval primitives: query analysis, entity linking, vector search, graph traversal, fusion."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field

from .extraction import Gazetteer
from .graph import PAPER, PropertyGraph
from .llm import LLMClient
from .schemas import Candidate, ChunkHit, PathHit, QueryPlan
from .vector import VectorIndex

# ------------------------------------------------------------------ planning
TARGET_PATTERNS: list[tuple[re.Pattern, str]] = [
    (
        re.compile(
            r"\b(?:which|what)\s+(?:\w+\s+)?(?:institutions?|universit(?:y|ies)|labs?|laborator(?:y|ies)|organi[sz]ations?|college)\b", re.I
        ),
        "Institution",
    ),
    (re.compile(r"\b(?:which|what)\s+(?:\w+\s+)?(?:datasets?|benchmarks?|corpus|corpora)\b", re.I), "Dataset"),
    (
        re.compile(
            r"\b(?:which|what)\s+(?:\w+\s+)?(?:methods?|models?|encoders?|approach(?:es)?|systems?|retrievers?|rerankers?|architectures?)\b",
            re.I,
        ),
        "Method",
    ),
    (re.compile(r"\b(?:which|what)\s+(?:\w+\s+)?tasks?\b", re.I), "Task"),
    (re.compile(r"\b(?:which|what)\s+(?:\w+\s+)?(?:authors?|researchers?|people|scientists?)\b|\bwho\b", re.I), "Author"),
    (re.compile(r"\bwhere\b", re.I), "Institution"),
]

# Each hint group is one "hop concept"; a group may map to several graph relations.
HINT_GROUPS: list[tuple[re.Pattern, tuple[str, ...]]] = [
    (re.compile(r"evaluat|benchmarked|tested|experiment", re.I), ("EVALUATED_ON",)),
    (re.compile(r"creat|introduc|releas|curat|construct", re.I), ("CREATED",)),
    (re.compile(r"propos|develop|invent|\bauthors? of\b|researchers? (?:who|that)", re.I), ("PROPOSED",)),
    (
        re.compile(r"institution|affiliat|\bwork(?:s|ing)?\b|\bwhere\b|home to|\bbased at\b|\bresearchers? at\b|\bat (?:the )?[A-Z]", re.I),
        ("AFFILIATED_WITH",),
    ),
    (re.compile(r"outperform|\bbeat|surpass|better than", re.I), ("OUTPERFORMS",)),
    (re.compile(r"extend|build(?:s)? on|built on|based on", re.I), ("EXTENDS",)),
    (re.compile(r"\btasks?\b|address|designed for|intended for|\btargets?\b", re.I), ("APPLIED_TO", "BENCHMARK_FOR")),
]


def heuristic_target(question: str) -> str:
    best: tuple[int, str] | None = None
    for pat, etype in TARGET_PATTERNS:
        m = pat.search(question)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), etype)
    return best[1] if best else "Any"


def heuristic_hints(question: str) -> tuple[list[str], int]:
    """Return (relation hints, number of distinct hop concepts)."""
    rels: list[str] = []
    groups = 0
    for pat, relations in HINT_GROUPS:
        if pat.search(question):
            groups += 1
            rels.extend(relations)
    return rels, groups


def classify_hops(n_groups: int, n_seeds: int, question: str) -> str:
    if n_groups >= 2:
        return "multi"
    if n_seeds >= 2 and re.search(r"\bboth\b|\btogether\b|\band\b", question, re.I):
        return "multi"  # intersection across documents
    return "single"


class EntityLinker:
    """Links question spans to graph nodes via every known alias (+ unique author surnames)."""

    def __init__(self, graph: PropertyGraph):
        self.graph = graph
        self.gazetteer = Gazetteer(max_ngram=7)
        self._by_name: dict[tuple[str, str], str] = {}
        surnames: dict[str, set[str]] = defaultdict(set)
        for n in graph.entity_nodes():
            self._by_name[(n.name, n.type)] = n.id
            for a in sorted(n.aliases):
                self.gazetteer.add(a, n.type, canonical=n.name)
            if n.type == "Author":
                surnames[n.name.split()[-1]].add(n.name)
        for surname, names in surnames.items():
            if len(names) == 1:
                self.gazetteer.add(surname, "Author", canonical=next(iter(names)))

    def link(self, text: str, types: set[str] | None = None) -> list[str]:
        ids = []
        for m in self.gazetteer.find(text, types):
            nid = self._by_name.get((m.canonical, m.type))
            if nid and nid not in ids:
                ids.append(nid)
        return ids

    def link_names(self, names: list[str]) -> list[str]:
        ids = []
        for name in names:
            node = self.graph.find(name)
            if node and node.type != PAPER and node.id not in ids:
                ids.append(node.id)
        return ids


PLAN_SYSTEM = """You plan retrieval over a scholarly knowledge graph.
Node types: Author, Institution, Method, Dataset, Task.
Relations: Author-AFFILIATED_WITH->Institution, Author-PROPOSED->Method, Author-CREATED->Dataset,
Method-EVALUATED_ON->Dataset, Method-APPLIED_TO->Task, Dataset-BENCHMARK_FOR->Task,
Method-OUTPERFORMS->Method, Method-EXTENDS->Method.
Return the named entities mentioned in the question (exact surface form), the node type of the
answer, and every relation on the reasoning chain from the named entities to the answer."""


@dataclass
class Analysis:
    plan: QueryPlan
    seeds: list[str]
    hop_type: str
    hint_groups: int


def analyze(question: str, linker: EntityLinker, llm: LLMClient) -> Analysis:
    rels, groups = heuristic_hints(question)
    seed_ids = linker.link(question)
    heuristic = QueryPlan(
        seed_entities=[linker.graph.nodes[i].name for i in seed_ids],
        target_type=heuristic_target(question),
        relation_hints=rels,
    )
    plan = llm.structured(PLAN_SYSTEM, f"Question: {question}", QueryPlan, fallback=lambda: heuristic)
    if plan is not heuristic:  # LLM plan: re-link its seeds and keep any heuristic seeds it missed
        seed_ids = list(dict.fromkeys(linker.link_names(plan.seed_entities) + seed_ids))
        groups = max(groups, len(set(plan.relation_hints) - {"BENCHMARK_FOR"}))
    return Analysis(plan, seed_ids, classify_hops(groups, len(seed_ids), question), groups)


# ------------------------------------------------------------------- vector
@dataclass
class VectorOutput:
    chunks: list[ChunkHit] = field(default_factory=list)
    papers: list[tuple[str, float]] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    support: dict[str, list[str]] = field(default_factory=dict)  # candidate -> papers


def vector_retrieve(question: str, index: VectorIndex, linker: EntityLinker, plan: QueryPlan, seeds: list[str], k: int) -> VectorOutput:
    hits = index.search(question, k=max(k * 2, 8))
    out = VectorOutput(chunks=[ChunkHit(chunk_id=c.id, paper_id=c.paper_id, score=round(s, 4), text=c.embed_text) for c, s in hits])
    paper_score: dict[str, float] = {}
    for c, s in hits:
        paper_score[c.paper_id] = max(paper_score.get(c.paper_id, -1.0), s)
    out.papers = sorted(paper_score.items(), key=lambda kv: -kv[1])

    # extractive answer candidates: target-typed entity mentions in the top chunks
    types = None if plan.target_type == "Any" else {plan.target_type}
    seed_names = {linker.graph.nodes[s].name for s in seeds}
    scores: dict[str, float] = defaultdict(float)
    support: dict[str, list[str]] = defaultdict(list)
    for rank, (c, s) in enumerate(hits[:k]):
        for nid in linker.link(c.text, types):
            node = linker.graph.nodes[nid]
            if node.name in seed_names:
                continue
            scores[(node.name, node.type)] += max(s, 0.0) / (1 + rank)
            if c.paper_id not in support[node.name]:
                support[node.name].append(c.paper_id)
    out.candidates = [Candidate(name=n, type=t, score=round(v, 4)) for (n, t), v in sorted(scores.items(), key=lambda kv: -kv[1])]
    out.support = dict(support)
    return out


# -------------------------------------------------------------------- graph
@dataclass
class GraphOutput:
    paths: list[PathHit] = field(default_factory=list)
    papers: list[tuple[str, float]] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    support: dict[str, list[str]] = field(default_factory=dict)
    coverage: dict[str, float] = field(default_factory=dict)  # candidate -> hint coverage of best path
    max_hops: int = 0


_CONCEPT = {"APPLIED_TO": "TASK", "BENCHMARK_FOR": "TASK"}


def concepts(rels) -> set[str]:
    """Collapse relations that express the same hop concept (a task link from a method or a dataset)."""
    return {_CONCEPT.get(r, r) for r in rels}


def _path_score(graph: PropertyGraph, edges, nodes, hints: set[str]) -> tuple[float, float, set[str]]:
    length = len(edges)
    rels = [_CONCEPT.get(e.rel, e.rel) for e in edges]
    # distinct matches: re-using one relation type (EXTENDS->EXTENDS) only counts once
    matched = len(set(rels) & hints)
    coverage = len(set(rels) & hints) / len(hints) if hints else 0.0
    hub_penalty = 0.05 * sum(math.log1p(graph.degree(n)) for n in nodes[1:-1])
    # typed ranking: reward covering the question's relations, penalise off-topic edges and length
    typed = 1.0 + coverage - 0.25 * (length - matched) - 0.1 * length
    score = (typed if hints else 1.0 - 0.3 * length) - hub_penalty
    return score, coverage, set(rels) & hints


def citation_cover(edge_papers: list[set[str]]) -> list[str]:
    """Greedy set cover: the fewest papers that jointly state every edge on a path.

    An AFFILIATED_WITH edge is restated by many papers; citing the one paper that also
    states another hop keeps citations precise.
    """
    uncovered = [set(ps) for ps in edge_papers if ps]
    chosen: list[str] = []
    while uncovered:
        counts: dict[str, int] = defaultdict(int)
        for ps in uncovered:
            for p in ps:
                counts[p] += 1
        best_p = min(counts, key=lambda p: (-counts[p], p))
        chosen.append(best_p)
        uncovered = [ps for ps in uncovered if best_p not in ps]
    # keep path order: papers for earlier hops first
    order = {p: i for i, ps in reversed(list(enumerate(edge_papers))) for p in ps}
    return sorted(chosen, key=lambda p: (order.get(p, 99), p))


def graph_traverse(graph: PropertyGraph, plan: QueryPlan, seeds: list[str], max_hops: int = 2, top_paths: int = 12) -> GraphOutput:
    """Seed entities -> k-hop simple paths -> typed path ranking -> candidate aggregation."""
    out = GraphOutput(max_hops=max_hops)
    if not seeds:
        return out
    hints = concepts(plan.relation_hints)
    target = plan.target_type
    seed_set = set(seeds)
    best: dict[tuple[str, str], tuple[float, set, list, list]] = {}  # (seed, cand) -> (score, matched, nodes, edges)

    def dfs(seed: str, nodes: list[str], edges: list, dirs: list[bool]) -> None:
        cur = nodes[-1]
        if edges and cur not in seed_set and (target == "Any" or graph.nodes[cur].type == target):
            score, _cov, matched = _path_score(graph, edges, nodes, hints)
            k = (seed, cur)
            if k not in best or score > best[k][0]:
                best[k] = (score, matched, list(nodes), list(zip(edges, dirs, strict=True)))
        if len(edges) >= max_hops:
            return
        for e, other, fwd in graph.neighbors(cur):
            if other not in nodes:
                nodes.append(other)
                edges.append(e)
                dirs.append(fwd)
                dfs(seed, nodes, edges, dirs)
                nodes.pop()
                edges.pop()
                dirs.pop()

    for s in seeds:
        dfs(s, [s], [], [])

    cand_score: dict[str, float] = defaultdict(float)
    cand_matched: dict[str, set] = defaultdict(set)
    for (_seed, cand), (score, matched, _n, _e) in best.items():
        cand_score[cand] += score
        cand_matched[cand] |= matched  # coverage is the union over the seeds' evidence paths
    cand_cov = {c: (len(m) / len(hints) if hints else 0.0) for c, m in cand_matched.items()}
    ranked = sorted(cand_score.items(), key=lambda kv: (-kv[1], graph.nodes[kv[0]].name))
    out.candidates = [Candidate(name=graph.nodes[c].name, type=graph.nodes[c].type, score=round(v, 4)) for c, v in ranked]
    out.coverage = {graph.nodes[c].name: round(cand_cov[c], 3) for c, _ in ranked}

    # evidence paths: best path from each seed to each top candidate, in candidate order
    paper_score: dict[str, float] = defaultdict(float)
    paths: list[PathHit] = []
    for rank, (cand, _v) in enumerate(ranked[:top_paths]):
        cname = graph.nodes[cand].name
        out.support[cname] = []
        for seed in seeds:
            if (seed, cand) not in best:
                continue
            score, _matched, nodes, edges = best[(seed, cand)]
            for e, _fwd in edges:
                for p in e.papers:
                    paper_score[p] += max(score, 0.05) / (1 + rank) / len(e.papers)
            papers = citation_cover([e.papers for e, _fwd in edges])
            out.support[cname].extend(p for p in papers if p not in out.support[cname])
            paths.append(
                PathHit(
                    nodes=[graph.nodes[n].name for n in nodes],
                    relations=[f"{e.rel}>" if fwd else f"<{e.rel}" for e, fwd in edges],
                    papers=papers,
                    score=round(score, 4),
                )
            )
    out.paths = paths[:top_paths]
    out.papers = sorted(paper_score.items(), key=lambda kv: -kv[1])
    return out


# ------------------------------------------------------------------- fusion
def _norm(pairs: list[tuple[str, float]]) -> dict[str, float]:
    if not pairs:
        return {}
    hi = max(v for _, v in pairs) or 1.0
    return {k: max(v, 0.0) / hi for k, v in pairs}


def fuse_papers(graph_papers: list[tuple[str, float]], vector_papers: list[tuple[str, float]], w_graph: float = 0.7) -> list[str]:
    g, v = _norm(graph_papers), _norm(vector_papers)
    fused = {p: w_graph * g.get(p, 0.0) + (1 - w_graph) * v.get(p, 0.0) for p in set(g) | set(v)}
    return [p for p, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))]


def fuse_candidates(graph_c: list[Candidate], vector_c: list[Candidate], w_vector: float = 0.1) -> list[Candidate]:
    if not graph_c:
        return vector_c
    g = _norm([(c.name, c.score) for c in graph_c])
    v = _norm([(c.name, c.score) for c in vector_c])
    types = {c.name: c.type for c in graph_c}
    fused = [Candidate(name=n, type=types[n], score=round(g[n] + w_vector * v.get(n, 0.0), 4)) for n in g]
    return sorted(fused, key=lambda c: (-c.score, c.name))


def top_answers(cands: list[Candidate], ratio: float = 0.95, limit: int = 3) -> list[Candidate]:
    if not cands:
        return []
    top = cands[0].score
    return [c for c in cands[:limit] if c.score >= top * ratio - 1e-9] if top > 0 else cands[:1]
