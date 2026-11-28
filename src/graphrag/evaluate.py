"""Evaluate vector / graph / hybrid (and auto-routed) retrieval on the hand-written question set.

    python -m graphrag.evaluate [--modes vector graph hybrid auto] [--out reports/eval_results.json]

Metrics
  accuracy      top answer entity is one of the gold answers (strict: first-ranked entity only)
  recall@k      |gold supporting papers in top-k retrieved papers| / |gold supporting papers|
  cite_prec     share of the answer's (verified) citations that are gold supporting papers
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from .corpus import load_questions
from .engine import GraphRAGEngine
from .synthesis import answer_entities
from .text import key

MODES = ("vector", "graph", "hybrid", "auto")


def is_correct(answer: str, candidates, gold: list[str]) -> bool:
    gold_keys = {key(g) for g in gold}
    ents = answer_entities(answer, candidates)
    if ents:
        # strict: the first-ranked entity that the answer actually names must be gold
        return key(ents[0]) in gold_keys
    return any(g in key(answer) for g in gold_keys)


def recall_at(ranked: list[str], gold: list[str], k: int) -> float:
    return len(set(ranked[:k]) & set(gold)) / len(gold) if gold else 0.0


def evaluate(engine: GraphRAGEngine | None = None, modes=MODES, questions: list[dict] | None = None) -> dict:
    engine = engine or GraphRAGEngine.from_sample()
    questions = questions or load_questions()
    rows = []
    for mode in modes:
        for q in questions:
            t0 = time.perf_counter()
            state = engine.run(q["question"], mode=mode)
            final, retrieval = state["final"], state["retrieval"]
            cited = final.cited_papers
            rows.append(
                {
                    "id": q["id"],
                    "mode": mode,
                    "route": state["route"],
                    "hops": q["hops"],
                    "answer": final.answer,
                    "correct": is_correct(final.answer, retrieval.candidates, q["answers"]),
                    "recall@3": recall_at(retrieval.papers, q["support"], 3),
                    "recall@5": recall_at(retrieval.papers, q["support"], 5),
                    "cite_prec": (len(set(cited) & set(q["support"])) / len(cited)) if cited else 0.0,
                    "retries": state.get("retries", 0),
                    "ms": (time.perf_counter() - t0) * 1000,
                }
            )
    return {"llm_mode": engine.llm.mode, "n_questions": len(questions), "summary": summarize(rows), "rows": rows}


def _agg(rows: list[dict]) -> dict:
    n = len(rows) or 1
    return {
        "n": len(rows),
        "accuracy": round(sum(r["correct"] for r in rows) / n, 3),
        "recall@3": round(sum(r["recall@3"] for r in rows) / n, 3),
        "recall@5": round(sum(r["recall@5"] for r in rows) / n, 3),
        "cite_prec": round(sum(r["cite_prec"] for r in rows) / n, 3),
        "retry_rate": round(sum(r["retries"] > 0 for r in rows) / n, 3),
        "p50_ms": round(sorted(r["ms"] for r in rows)[len(rows) // 2], 1) if rows else 0.0,
    }


def summarize(rows: list[dict]) -> dict:
    out: dict = defaultdict(dict)
    for mode in dict.fromkeys(r["mode"] for r in rows):
        mr = [r for r in rows if r["mode"] == mode]
        out[mode]["all"] = _agg(mr)
        out[mode]["single-hop"] = _agg([r for r in mr if r["hops"] == 1])
        out[mode]["multi-hop"] = _agg([r for r in mr if r["hops"] > 1])
        out[mode]["2-hop"] = _agg([r for r in mr if r["hops"] == 2])
        out[mode]["3-hop"] = _agg([r for r in mr if r["hops"] == 3])
    return dict(out)


def format_table(summary: dict) -> str:
    lines = [
        "| mode | subset | n | accuracy | recall@3 | recall@5 | cite precision | retry rate |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode, subsets in summary.items():
        for subset in ("all", "single-hop", "multi-hop", "2-hop", "3-hop"):
            s = subsets[subset]
            lines.append(
                f"| {mode} | {subset} | {s['n']} | {s['accuracy']:.2f} | {s['recall@3']:.2f} | "
                f"{s['recall@5']:.2f} | {s['cite_prec']:.2f} | {s['retry_rate']:.2f} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--out", default="reports/eval_results.json")
    ap.add_argument("--questions", default=None, help="YAML question file (default: data/eval_questions.yaml)")
    ap.add_argument(
        "--ablations", action="store_true", help="also run graph mode without the verify->re-traverse loop and without relation hints"
    )
    ap.add_argument("--show-errors", action="store_true", help="print every incorrect answer")
    args = ap.parse_args(argv)
    questions = load_questions(Path(args.questions)) if args.questions else None
    result = evaluate(modes=args.modes, questions=questions)
    print(f"LLM mode: {result['llm_mode']} | questions: {result['n_questions']}\n")
    print(format_table(result["summary"]))
    if args.ablations:
        ablations = {
            "graph, fixed 2 hops (no verify loop)": GraphRAGEngine.from_sample(max_retries=0),
            "graph, untyped path ranking (no relation hints)": GraphRAGEngine.from_sample(use_hints=False),
        }
        result["ablations"] = {}
        print("\nAblations (graph mode):")
        for name, eng in ablations.items():
            s = evaluate(eng, modes=("graph",))["summary"]["graph"]
            result["ablations"][name] = s
            print(
                f"  {name}: accuracy all={s['all']['accuracy']:.2f} multi-hop={s['multi-hop']['accuracy']:.2f} "
                f"3-hop={s['3-hop']['accuracy']:.2f} | recall@3 multi-hop={s['multi-hop']['recall@3']:.2f}"
            )
    if args.show_errors:
        print("\nIncorrect answers:")
        for r in result["rows"]:
            if not r["correct"]:
                print(f"  [{r['mode']:6}] {r['id']} ({r['hops']}-hop): {r['answer']}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
        Path(args.out).with_suffix(".md").write_text(format_table(result["summary"]) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
