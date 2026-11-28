"""Pure-python in-memory property graph with provenance on every edge."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from difflib import get_close_matches

from .text import key

PAPER = "Paper"


@dataclass
class Node:
    id: str
    type: str
    name: str
    aliases: set[str] = field(default_factory=set)
    papers: set[str] = field(default_factory=set)
    props: dict = field(default_factory=dict)
    community: int | None = None


@dataclass
class Edge:
    src: str
    rel: str
    dst: str
    papers: set[str] = field(default_factory=set)


def node_id(etype: str, name: str) -> str:
    return f"{etype.lower()}:{key(name)}"


class PropertyGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: dict[tuple[str, str, str], Edge] = {}
        self._out: dict[str, list[Edge]] = defaultdict(list)
        self._in: dict[str, list[Edge]] = defaultdict(list)
        self._alias: dict[str, set[str]] = defaultdict(set)

    # ---------------------------------------------------------------- build
    def add_node(self, etype: str, name: str, aliases=(), paper: str | None = None, **props) -> Node:
        nid = node_id(etype, name)
        node = self.nodes.get(nid)
        if node is None:
            node = self.nodes[nid] = Node(nid, etype, name)
        for a in {name, *aliases}:
            node.aliases.add(a)
            self._alias[key(a)].add(nid)
        if paper:
            node.papers.add(paper)
        node.props.update(props)
        return node

    def add_edge(self, src: str, rel: str, dst: str, paper: str | None = None) -> Edge:
        if src == dst:
            raise ValueError("self-loops are not allowed")
        k = (src, rel, dst)
        edge = self.edges.get(k)
        if edge is None:
            edge = self.edges[k] = Edge(src, rel, dst)
            self._out[src].append(edge)
            self._in[dst].append(edge)
        if paper:
            edge.papers.add(paper)
        return edge

    # ---------------------------------------------------------------- query
    def neighbors(self, nid: str, include_papers: bool = False) -> Iterator[tuple[Edge, str, bool]]:
        """Yield (edge, other_node_id, is_forward) treating the graph as undirected."""
        for e in self._out.get(nid, ()):
            if include_papers or self.nodes[e.dst].type != PAPER:
                yield e, e.dst, True
        for e in self._in.get(nid, ()):
            if include_papers or self.nodes[e.src].type != PAPER:
                yield e, e.src, False

    def degree(self, nid: str, include_papers: bool = False) -> int:
        return sum(1 for _ in self.neighbors(nid, include_papers))

    def entity_nodes(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.type != PAPER]

    def find(self, name: str, etype: str | None = None, fuzzy: bool = True) -> Node | None:
        k = key(name)
        cands = [self.nodes[i] for i in self._alias.get(k, ()) if etype is None or self.nodes[i].type == etype]
        if not cands and fuzzy and len(k) >= 4:
            pool = [a for a, ids in self._alias.items() if etype is None or any(self.nodes[i].type == etype for i in ids)]
            close = get_close_matches(k, pool, n=1, cutoff=0.85)
            if close:
                cands = [self.nodes[i] for i in self._alias[close[0]] if etype is None or self.nodes[i].type == etype]
        if not cands:
            return None
        return max(cands, key=lambda n: (n.type != PAPER, self.degree(n.id)))

    def stats(self) -> dict:
        by_type: dict[str, int] = defaultdict(int)
        for n in self.nodes.values():
            by_type[n.type] += 1
        by_rel: dict[str, int] = defaultdict(int)
        for e in self.edges.values():
            by_rel[e.rel] += 1
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "nodes_by_type": dict(sorted(by_type.items())),
            "edges_by_relation": dict(sorted(by_rel.items())),
        }

    def entity_view(self, node: Node) -> dict:
        rels = []
        for e, other, fwd in self.neighbors(node.id, include_papers=True):
            o = self.nodes[other]
            rels.append(
                {
                    "direction": "out" if fwd else "in",
                    "relation": e.rel,
                    "node": {"id": o.id, "name": o.name, "type": o.type},
                    "papers": sorted(e.papers),
                }
            )
        rels.sort(key=lambda r: (r["relation"], r["node"]["name"]))
        return {
            "id": node.id,
            "name": node.name,
            "type": node.type,
            "aliases": sorted(node.aliases),
            "papers": sorted(node.papers),
            "community": node.community,
            "properties": node.props,
            "relations": rels,
        }

    # --------------------------------------------------------------- export
    def to_json(self, include_papers: bool = True) -> dict:
        keep = {nid for nid, n in self.nodes.items() if include_papers or n.type != PAPER}
        return {
            "nodes": [
                {
                    "id": n.id,
                    "name": n.name,
                    "type": n.type,
                    "community": n.community,
                    "degree": self.degree(n.id, include_papers),
                    "papers": sorted(n.papers),
                }
                for n in sorted(self.nodes.values(), key=lambda n: n.id)
                if n.id in keep
            ],
            "links": [
                {"source": e.src, "target": e.dst, "relation": e.rel, "papers": sorted(e.papers)}
                for e in sorted(self.edges.values(), key=lambda e: (e.src, e.rel, e.dst))
                if e.src in keep and e.dst in keep
            ],
        }

    def to_cypher(self) -> str:
        """Idempotent Cypher script (MERGE everywhere) for loading into Neo4j via cypher-shell."""

        def lit(v) -> str:
            return json.dumps(v, ensure_ascii=False)

        lines = ["// GraphRAG Scholar export - load with: cypher-shell -f graph.cypher"]
        for label in sorted({n.type for n in self.nodes.values()}):
            lines.append(f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE;")
        for n in sorted(self.nodes.values(), key=lambda n: n.id):
            props = {"name": n.name, "aliases": sorted(n.aliases), "papers": sorted(n.papers)}
            if n.community is not None:
                props["community"] = n.community
            props.update({k: v for k, v in n.props.items() if isinstance(v, (str, int, float))})
            sets = ", ".join(f"n.{k} = {lit(v)}" for k, v in props.items())
            lines.append(f"MERGE (n:{n.type} {{id: {lit(n.id)}}}) SET {sets};")
        for e in sorted(self.edges.values(), key=lambda e: (e.src, e.rel, e.dst)):
            s, d = self.nodes[e.src], self.nodes[e.dst]
            lines.append(
                f"MATCH (a:{s.type} {{id: {lit(s.id)}}}), (b:{d.type} {{id: {lit(d.id)}}}) "
                f"MERGE (a)-[r:{e.rel}]->(b) SET r.papers = {lit(sorted(e.papers))};"
            )
        return "\n".join(lines) + "\n"
