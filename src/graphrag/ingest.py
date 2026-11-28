"""Ingestion pipeline: chunk -> extract -> resolve entities -> lift relations -> property graph."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .graph import PAPER, PropertyGraph, node_id
from .resolution import EntityResolver, ResolutionResult
from .schemas import THIS_PAPER, Chunk, ExtractionResult, Paper

# Argument types implied by each raw relation: (head type, tail type); None = THIS_PAPER
SIGNATURES: dict[str, tuple[str | None, str]] = {
    "AUTHORED_BY": (None, "Author"),
    "AFFILIATED_WITH": ("Author", "Institution"),
    "PROPOSES": (None, "Method"),
    "INTRODUCES": (None, "Dataset"),
    "EVALUATED_ON": ("Method", "Dataset"),
    "ADDRESSES": (None, "Task"),
    "OUTPERFORMS": ("Method", "Method"),
    "EXTENDS": ("Method", "Method"),
}


@dataclass
class IngestReport:
    papers: int = 0
    chunks: int = 0
    raw_relations: int = 0
    extractor: str = "rules"
    merges: list[dict] = field(default_factory=list)
    dropped_relations: int = 0


def collect_mentions(extractions: dict[str, ExtractionResult]) -> list[tuple[str, str]]:
    mentions: list[tuple[str, str]] = []
    for res in extractions.values():
        typed = {e.name: e.type for e in res.entities}
        for e in res.entities:
            mentions.append((e.type, e.name))
        for r in res.relations:
            htype, ttype = SIGNATURES[r.relation]
            if r.head != THIS_PAPER:
                mentions.append((typed.get(r.head, htype or "Method"), r.head))
            mentions.append((typed.get(r.tail, ttype), r.tail))
    return mentions


def build_graph(
    papers: list[Paper],
    chunks: list[Chunk],
    extractions: dict[str, ExtractionResult],
    resolver: EntityResolver | None = None,
) -> tuple[PropertyGraph, ResolutionResult, IngestReport]:
    resolver = resolver or EntityResolver()
    resolution = resolver.resolve(collect_mentions(extractions))
    graph = PropertyGraph()
    report = IngestReport(papers=len(papers), chunks=len(chunks), merges=resolution.merges)

    # aliases per canonical entity, for linking queries by any surface form
    aliases: dict[tuple[str, str], set[str]] = defaultdict(set)
    for (etype, surface), canon in resolution.canonical.items():
        aliases[(etype, canon)].add(surface)

    chunks_by_paper: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        chunks_by_paper[c.paper_id].append(c)

    for paper in papers:
        pid = paper.id
        graph.add_node(PAPER, pid, aliases=[paper.title], title=paper.title, year=paper.year or 0, venue=paper.venue)
        pnode = node_id(PAPER, pid)
        facts: dict[str, set[str]] = defaultdict(set)
        triples: list[tuple[str, str, str, str, str]] = []  # (htype, head, rel, ttype, tail)

        def ent(etype: str, surface: str, pid: str = pid) -> str:
            canon = resolution.resolve(etype, surface)
            graph.add_node(etype, canon, aliases=aliases.get((etype, canon), ()), paper=pid)
            return canon

        for chunk in chunks_by_paper[pid]:
            res = extractions.get(chunk.id)
            if not res:
                continue
            typed = {e.name: e.type for e in res.entities}
            for e in res.entities:
                canon = ent(e.type, e.name)
                graph.add_edge(pnode, "MENTIONS", node_id(e.type, canon), paper=pid)
            for r in res.relations:
                report.raw_relations += 1
                htype, ttype = SIGNATURES[r.relation]
                ttype = typed.get(r.tail, ttype)
                tail = ent(ttype, r.tail)
                if r.head == THIS_PAPER:
                    facts[r.relation].add(f"{ttype}|{tail}")
                    if r.relation in ("EVALUATED_ON", "OUTPERFORMS", "EXTENDS"):
                        triples.append(("Method", THIS_PAPER, r.relation, ttype, tail))
                else:
                    htype = typed.get(r.head, htype or "Method")
                    triples.append((htype, ent(htype, r.head), r.relation, ttype, tail))

        def of(rel: str, etype: str, facts=facts) -> list[str]:
            return sorted(v.split("|", 1)[1] for v in facts[rel] if v.startswith(etype + "|"))

        authors, methods = of("AUTHORED_BY", "Author"), of("PROPOSES", "Method")
        datasets, tasks = of("INTRODUCES", "Dataset"), of("ADDRESSES", "Task")

        def link(htype, head, rel, ttype, tail, pid: str = pid) -> None:
            if (htype, head) != (ttype, tail):
                graph.add_edge(node_id(htype, head), rel, node_id(ttype, tail), paper=pid)

        for a in authors:
            graph.add_edge(node_id("Author", a), "AUTHORED", pnode, paper=pid)
            for m in methods:
                link("Author", a, "PROPOSED", "Method", m)
            for d in datasets:
                link("Author", a, "CREATED", "Dataset", d)
        for m in methods:
            graph.add_edge(pnode, "DESCRIBES", node_id("Method", m), paper=pid)
            for t in tasks:
                link("Method", m, "APPLIED_TO", "Task", t)
        for d in datasets:
            graph.add_edge(pnode, "DESCRIBES", node_id("Dataset", d), paper=pid)
            for t in tasks:
                link("Dataset", d, "BENCHMARK_FOR", "Task", t)

        for htype, head, rel, ttype, tail in triples:
            heads = methods if head == THIS_PAPER else [head]
            if not heads:
                report.dropped_relations += 1  # e.g. a survey's "results on X" with no own method
            for h in heads:
                if rel == "EVALUATED_ON" and ttype != "Dataset":
                    continue
                link(htype, h, rel, ttype, tail)
    return graph, resolution, report
