"""Command-line interface: `graphrag query "..." --mode hybrid` and friends."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _engine():
    from .engine import GraphRAGEngine

    return GraphRAGEngine.from_sample()


def cmd_query(args) -> int:
    resp = _engine().query(args.question, mode=args.mode, top_k=args.top_k)
    if args.json:
        print(resp.model_dump_json(indent=2))
        return 0
    print(f"Q: {resp.question}")
    print(f"A: {resp.answer}")
    print(f"   citations: {', '.join(resp.citations) or '-'}")
    print(f"   route: {resp.route} ({resp.hop_type}-hop) | retries: {resp.retries} | llm: {resp.llm_mode}")
    print(f"   reasoning: {resp.reasoning}")
    if resp.retrieval.paths:
        print("   top paths:")
        for p in resp.retrieval.paths[:3]:
            print(f"     {p.score:+.2f}  {p.render()}  {p.papers}")
    print("   timings: " + ", ".join(f"{t['node']}={t['ms']:.1f}ms" for t in resp.timings_ms))
    return 0


def cmd_ingest(args) -> int:
    stats = _engine().ingest_stats
    print(json.dumps(stats, indent=2))
    return 0


def cmd_entity(args) -> int:
    view = _engine().entity(args.name)
    if view is None:
        print(f"no entity matching '{args.name}'", file=sys.stderr)
        return 1
    print(json.dumps(view, indent=2))
    return 0


def cmd_export(args) -> int:
    engine = _engine()
    if args.format == "cypher":
        text = engine.graph.to_cypher()
    elif args.format == "mermaid":
        text = engine.pipeline_mermaid()
    else:
        text = json.dumps(engine.export(), indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text)
        print(f"wrote {args.output}")
    else:
        print(text)
    return 0


def cmd_neo4j(args) -> int:
    from .neo4j_sink import push_to_neo4j

    n = push_to_neo4j(_engine().graph, args.uri, args.user, args.password)
    print(f"pushed {n} statements to {args.uri}")
    return 0


def cmd_evaluate(args) -> int:
    from .evaluate import main as eval_main

    eval_main(["--out", args.out] + (["--ablations"] if args.ablations else []))
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("graphrag.api:app", host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="graphrag", description="GraphRAG Scholar: knowledge-graph RAG over research papers")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    q = sub.add_parser("query", help="ask a question")
    q.add_argument("question")
    q.add_argument("--mode", choices=["vector", "graph", "hybrid", "auto"], default="hybrid")
    q.add_argument("--top-k", type=int, default=5)
    q.add_argument("--json", action="store_true", help="print the full response as JSON")
    q.set_defaults(func=cmd_query)

    sub.add_parser("ingest", help="build the graph from data/ and print statistics").set_defaults(func=cmd_ingest)

    e = sub.add_parser("entity", help="show an entity and its relations")
    e.add_argument("name")
    e.set_defaults(func=cmd_entity)

    x = sub.add_parser("export", help="export the graph (json / cypher) or the pipeline (mermaid)")
    x.add_argument("--format", choices=["json", "cypher", "mermaid"], default="json")
    x.add_argument("-o", "--output")
    x.set_defaults(func=cmd_export)

    n = sub.add_parser("push-neo4j", help="write the graph to a running Neo4j (requires the neo4j driver)")
    n.add_argument("--uri", default="bolt://localhost:7687")
    n.add_argument("--user", default="neo4j")
    n.add_argument("--password", default="graphrag-dev")
    n.set_defaults(func=cmd_neo4j)

    v = sub.add_parser("evaluate", help="run the evaluation suite")
    v.add_argument("--out", default="reports/eval_results.json")
    v.add_argument("--ablations", action="store_true")
    v.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("serve", help="run the API server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
