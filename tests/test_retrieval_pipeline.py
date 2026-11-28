import pytest

from graphrag.evaluate import evaluate, is_correct, recall_at
from graphrag.pipeline import effective_route, route_after_analysis, route_after_verification
from graphrag.retrieval import citation_cover, classify_hops, heuristic_hints, heuristic_target

MULTI = "Where do the creators of the dataset on which LatticeRAG was evaluated work?"
SINGLE = "Who proposed the PathWeaver method?"


# ----------------------------------------------------------------- analysis
@pytest.mark.parametrize(
    "question,target",
    [
        ("Which institution is Lena Okafor affiliated with?", "Institution"),
        ("On which dataset was Osprey evaluated?", "Dataset"),
        ("Which encoder does Thimble build on?", "Method"),
        ("Who created the MedLinkQA dataset?", "Author"),
        ("Where do the creators of OrbitQA work?", "Institution"),
        ("Which task does CascadeKG address?", "Task"),
    ],
)
def test_target_type_detection(question, target):
    assert heuristic_target(question) == target


def test_hop_classification():
    _, g_multi = heuristic_hints(MULTI)
    _, g_single = heuristic_hints(SINGLE)
    assert classify_hops(g_multi, 1, MULTI) == "multi"
    assert classify_hops(g_single, 1, SINGLE) == "single"
    assert classify_hops(1, 2, "Which encoder is extended by both HELIX and Osprey?") == "multi"


# ------------------------------------------------------------------ routing
def test_route_after_analysis_fans_out_for_hybrid():
    assert route_after_analysis({"route": "vector"}) == "vector_retrieve"
    assert route_after_analysis({"route": "graph"}) == "graph_traverse"
    assert route_after_analysis({"route": "hybrid"}) == ["vector_retrieve", "graph_traverse"]


def test_auto_mode_routes_by_hop_type():
    assert effective_route("auto", "single") == "vector"
    assert effective_route("auto", "multi") == "hybrid"
    assert effective_route("graph", "single") == "graph"


def test_verification_router_retries_once_then_answers():
    bad = {"verification": {"ok": False}, "route": "graph", "retries": 0}
    assert route_after_verification(bad) == "graph_traverse"
    assert route_after_verification({**bad, "retries": 1}) == "answer"
    assert route_after_verification({**bad, "route": "vector"}) == "answer"  # no graph to expand
    assert route_after_verification({**bad, "verification": {"ok": True}}) == "answer"


def test_auto_routing_end_to_end(engine):
    single = engine.query(SINGLE, mode="auto")
    multi = engine.query(MULTI, mode="auto")
    assert (single.hop_type, single.route) == ("single", "vector")
    assert (multi.hop_type, multi.route) == ("multi", "hybrid")
    nodes = [t["node"] for t in multi.timings_ms]
    assert "vector_retrieve" in nodes and "graph_traverse" in nodes
    assert "graph_traverse" not in [t["node"] for t in single.timings_ms]


# ---------------------------------------------------------------- retrieval
def test_three_hop_question_triggers_hop_expansion(engine):
    resp = engine.query(MULTI, mode="graph")
    assert resp.answer == "Tamsin College"
    assert resp.retries == 1  # 2-hop traversal could not cover the relations; re-traversed with 3 hops
    assert [t["node"] for t in resp.timings_ms].count("graph_traverse") == 2
    assert resp.verification["ok"] and resp.verification["path_coverage"] == 1.0
    assert {"P07", "P08"} <= set(resp.citations)
    assert resp.retrieval.paths[0].render().startswith("LatticeRAG -[EVALUATED_ON]-> MedLinkQA")


def test_vector_only_fails_where_graph_succeeds(engine):
    q = "Who created the dataset on which LatticeRAG was evaluated?"
    vec, gr = engine.query(q, mode="vector"), engine.query(q, mode="graph")
    gold = ["Hana Kowalczyk", "Aiko Mori"]
    assert not is_correct(vec.answer, vec.retrieval.candidates, gold)
    assert is_correct(gr.answer, gr.retrieval.candidates, gold)


def test_citations_are_verified_subset_of_retrieved(engine):
    for mode in ("vector", "graph", "hybrid"):
        resp = engine.query("Which method does Vesper outperform?", mode=mode)
        assert resp.answer.startswith("MERIDIAN")
        assert resp.citations and set(resp.citations) <= set(engine.run(resp.question, mode)["retrieval"].papers)
        assert not resp.verification["unsupported"]


def test_citation_cover_prefers_papers_spanning_hops():
    assert citation_cover([{"P07"}, {"P08"}, {"P08", "P16", "P25"}]) == ["P07", "P08"]


def test_metrics_helpers():
    assert recall_at(["P1", "P2", "P3"], ["P3", "P9"], 3) == 0.5
    assert is_correct("Tamsin College", [], ["Tamsin College"])


def test_evaluation_graph_beats_vector_on_multi_hop(engine):
    result = evaluate(engine, modes=("vector", "graph", "hybrid"))
    s = result["summary"]
    for mode in ("graph", "hybrid"):
        assert s[mode]["multi-hop"]["accuracy"] > s["vector"]["multi-hop"]["accuracy"] + 0.3
        assert s[mode]["multi-hop"]["recall@3"] > s["vector"]["multi-hop"]["recall@3"]
    assert s["vector"]["single-hop"]["accuracy"] >= 0.8  # vector RAG is fine for lookups


def test_mermaid_and_exports(engine):
    mermaid = engine.pipeline_mermaid()
    for node in ("analyze_query", "vector_retrieve", "graph_traverse", "fuse", "synthesize", "verify_citations", "answer"):
        assert node in mermaid
    cypher = engine.graph.to_cypher()
    assert "MERGE (n:Method" in cypher and "[r:EVALUATED_ON]" in cypher


def test_llm_plan_is_used_when_available(engine):
    """A (stubbed) online planner can rescue paraphrases the keyword heuristics miss."""
    from graphrag.retrieval import analyze
    from graphrag.schemas import QueryPlan

    class StubLLM:
        offline = False
        mode = "stub"

        def structured(self, system, prompt, schema, fallback, effort="medium"):
            if schema is QueryPlan:
                return QueryPlan(
                    seed_entities=["Lattice RAG"], target_type="Institution", relation_hints=["EVALUATED_ON", "CREATED", "AFFILIATED_WITH"]
                )
            return fallback()

    a = analyze("LatticeRAG reports results on a biomedical benchmark. Which college assembled it?", engine.linker, StubLLM())
    assert a.plan.target_type == "Institution" and a.hop_type == "multi"
    assert engine.graph.nodes[a.seeds[0]].name == "LatticeRAG"  # fuzzy-linked "Lattice RAG"
