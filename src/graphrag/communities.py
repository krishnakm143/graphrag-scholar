"""Community detection (weighted label propagation) and community summaries."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

from .graph import PropertyGraph
from .llm import LLMClient
from .schemas import CommunitySummary

SUMMARY_SYSTEM = (
    "You summarise a cluster of a scholarly knowledge graph for a research analyst. "
    "Write a short title and a 2-3 sentence summary naming the main methods, datasets, "
    "institutions and how they relate. Use only the facts given."
)


def label_propagation(graph: PropertyGraph, seed: int = 7, max_iter: int = 50) -> dict[str, int]:
    """Asynchronous label propagation over entity nodes; edge weight = #supporting papers.

    Deterministic for a given seed: node visiting order is shuffled with a fixed RNG and
    ties are broken by keeping the current label, then by the smallest label.
    """
    nodes = sorted(n.id for n in graph.entity_nodes())
    labels = {nid: i for i, nid in enumerate(nodes)}
    rng = random.Random(seed)
    for _ in range(max_iter):
        changed = False
        order = nodes[:]
        rng.shuffle(order)
        for nid in order:
            weights: Counter = Counter()
            for e, other, _fwd in graph.neighbors(nid):
                weights[labels[other]] += max(1, len(e.papers))
            if not weights:
                continue
            best = max(weights.values())
            top = sorted(lbl for lbl, w in weights.items() if w == best)
            new = labels[nid] if labels[nid] in top else top[0]
            if new != labels[nid]:
                labels[nid], changed = new, True
        if not changed:
            break
    # relabel to dense ids ordered by community size (0 = largest)
    sizes = Counter(labels.values())
    remap = {old: i for i, (old, _) in enumerate(sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0])))}
    return {nid: remap[lbl] for nid, lbl in labels.items()}


def summarize_communities(graph: PropertyGraph, assignment: dict[str, int], llm: LLMClient) -> list[dict]:
    members: dict[int, list[str]] = defaultdict(list)
    for nid, cid in assignment.items():
        graph.nodes[nid].community = cid
        members[cid].append(nid)

    out = []
    for cid in sorted(members):
        ids = set(members[cid])
        by_type: dict[str, list[str]] = defaultdict(list)
        for nid in sorted(ids, key=lambda i: -graph.degree(i)):
            by_type[graph.nodes[nid].type].append(graph.nodes[nid].name)
        internal = [e for e in graph.edges.values() if e.src in ids and e.dst in ids]
        paper_counts = Counter(p for e in internal for p in e.papers)
        key_papers = [p for p, _ in paper_counts.most_common(5)]
        facts = [f"{graph.nodes[e.src].name} {e.rel} {graph.nodes[e.dst].name}" for e in internal[:40]]
        hub = max(ids, key=graph.degree)

        def fallback(by_type=by_type, hub=hub, ids=ids, key_papers=key_papers) -> CommunitySummary:
            parts = [
                f"{label}: {', '.join(by_type[t][:4])}"
                for t, label in (("Method", "methods"), ("Dataset", "datasets"), ("Institution", "institutions"), ("Task", "tasks"))
                if by_type.get(t)
            ]
            return CommunitySummary(
                title=f"{graph.nodes[hub].name} cluster",
                summary=f"{len(ids)} entities centred on {graph.nodes[hub].name}. "
                + "; ".join(parts)
                + (f". Key papers: {', '.join(key_papers)}." if key_papers else "."),
            )

        summary = llm.structured(SUMMARY_SYSTEM, "\n".join(facts), CommunitySummary, fallback=fallback) if len(ids) > 2 else fallback()
        out.append(
            {
                "id": cid,
                "size": len(ids),
                "title": summary.title,
                "summary": summary.summary,
                "members": {t: v for t, v in sorted(by_type.items())},
                "key_papers": key_papers,
            }
        )
    return out
