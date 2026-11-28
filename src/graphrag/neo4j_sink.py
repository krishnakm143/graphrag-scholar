"""Optional Neo4j writer. The `neo4j` driver is not a core dependency: install with
`pip install -e ".[neo4j]"`. Without it, use `graphrag export --format cypher` + cypher-shell."""

from __future__ import annotations

from .graph import PropertyGraph


def push_to_neo4j(graph: PropertyGraph, uri: str, user: str, password: str) -> int:
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise SystemExit("neo4j driver not installed: pip install 'graphrag-scholar[neo4j]'") from exc
    statements = [s for s in graph.to_cypher().splitlines() if s and not s.startswith("//")]
    with GraphDatabase.driver(uri, auth=(user, password)) as driver, driver.session() as session:
        for stmt in statements:
            session.run(stmt.rstrip(";"))
    return len(statements)
