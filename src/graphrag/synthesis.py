"""Answer synthesis with paper citations, and citation verification."""

from __future__ import annotations

import re

from .graph import PropertyGraph
from .llm import LLMClient
from .retrieval import top_answers
from .schemas import Candidate, Paper, RetrievalResult, SynthesizedAnswer
from .text import key

SYNTH_SYSTEM = """You answer questions about research papers using ONLY the supplied evidence.
Evidence consists of knowledge-graph reasoning paths (each tagged with the paper ids that state
each fact) and retrieved text chunks (tagged with their paper id). Give a short, direct answer
(an entity name or a few names), cite every paper id you relied on in cited_papers, and explain
the reasoning chain in one or two sentences. If the evidence is insufficient, say so."""


def build_context(retrieval: RetrievalResult, max_paths: int = 8, max_chunks: int = 6) -> str:
    lines = [f"Answer type: {retrieval.plan.target_type}"]
    if retrieval.paths:
        lines.append("Graph paths:")
        lines += [f"- {p.render()} [papers: {', '.join(p.papers)}]" for p in retrieval.paths[:max_paths]]
    if retrieval.chunks:
        lines.append("Text chunks:")
        lines += [f"- [{c.paper_id}] {c.text}" for c in retrieval.chunks[:max_chunks]]
    if retrieval.candidates:
        lines.append("Ranked candidate answers: " + ", ".join(c.name for c in retrieval.candidates[:5]))
    return "\n".join(lines)


def extractive_answer(retrieval: RetrievalResult, support: dict[str, list[str]]) -> SynthesizedAnswer:
    """Offline synthesis: top-ranked candidate(s) + the papers on their evidence paths/chunks."""
    answers = top_answers(retrieval.candidates)
    if not answers:
        if retrieval.chunks:
            c = retrieval.chunks[0]
            sentence = c.text.split("\n", 1)[-1].split(". ")[0]
            return SynthesizedAnswer(
                answer=sentence, cited_papers=[c.paper_id], reasoning="No typed answer found; returning the best-matching passage."
            )
        return SynthesizedAnswer(answer="I could not find an answer in the corpus.", cited_papers=[], reasoning="No evidence retrieved.")
    names = [a.name for a in answers]
    cited: list[str] = []
    for n in names:
        for p in support.get(n, [])[:3]:
            if p not in cited:
                cited.append(p)
    path = next((p for p in retrieval.paths if p.nodes[-1] == names[0]), None)
    reasoning = f"Graph path: {path.render()}" if path else f"Mentioned in top retrieved chunks of {', '.join(cited) or 'the corpus'}."
    return SynthesizedAnswer(answer=" and ".join(names), cited_papers=cited, reasoning=reasoning)


def synthesize(question: str, retrieval: RetrievalResult, support: dict[str, list[str]], llm: LLMClient) -> SynthesizedAnswer:
    prompt = f"Question: {question}\n\nEvidence:\n{build_context(retrieval)}"
    return llm.structured(SYNTH_SYSTEM, prompt, SynthesizedAnswer, fallback=lambda: extractive_answer(retrieval, support))


def answer_entities(answer: str, candidates: list[Candidate]) -> list[str]:
    """Candidate names that literally occur in the (possibly free-text) answer."""
    k = key(answer)
    return [c.name for c in candidates if key(c.name) and key(c.name) in k]


def verify_citations(
    answer: SynthesizedAnswer,
    retrieval: RetrievalResult,
    graph: PropertyGraph,
    papers: dict[str, Paper],
    coverage: dict[str, float],
    support: dict[str, list[str]] | None = None,
) -> dict:
    """Check every citation is (a) in the retrieved set and (b) supports the claim, i.e. it either
    mentions an answer entity or states a fact on the evidence path that ends at the answer;
    for graph modes also check (c) the best reasoning path covers the question's relations."""
    retrieved = set(retrieval.papers)
    entities = answer_entities(answer.answer, retrieval.candidates)
    entity_papers: set[str] = set()
    for name in entities:
        node = graph.find(name, fuzzy=False)
        if node:
            entity_papers |= node.papers
        entity_papers |= set((support or {}).get(name, []))
    supported, unsupported = [], []
    for pid in answer.cited_papers:
        pid = pid.strip()
        in_set = pid in retrieved
        mentions = pid in entity_papers or (pid in papers and any(re.search(re.escape(n), papers[pid].render(), re.I) for n in entities))
        (supported if in_set and mentions else unsupported).append(pid)
    path_coverage = max((coverage.get(n, 0.0) for n in entities), default=0.0)
    needs_hints = bool(retrieval.plan.relation_hints) and retrieval.mode != "vector"
    chain_ok = (not needs_hints) or path_coverage >= 0.999
    return {
        "supported": supported,
        "unsupported": unsupported,
        "answer_entities": entities,
        "path_coverage": round(path_coverage, 3),
        "ok": bool(supported) and not unsupported and chain_ok,
    }
