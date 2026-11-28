from graphrag.corpus import chunk_paper, load_papers, load_vocabulary
from graphrag.extraction import Gazetteer, RuleExtractor, parse_authors_line
from graphrag.resolution import EntityResolver
from graphrag.schemas import THIS_PAPER, Chunk, Paper


def _triples(res):
    return {(r.head, r.relation, r.tail) for r in res.relations}


def test_corpus_and_chunking():
    papers = load_papers()
    assert len(papers) == 30
    chunks = chunk_paper(papers[0])
    assert chunks[0].kind == "header" and "Authors:" in chunks[0].text
    assert all(c.paper_id == "P01" and c.context == papers[0].title for c in chunks)
    assert len(chunks) >= 3  # header + sentence windows


def test_authors_line_parsing_keeps_affiliations_and_strips_titles():
    text = "Title: X\nAuthors: Dr. Lena Okafor (Kestrel Inst. of Technology); Mateo Ruiz (Kestrel Institute of Technology)"
    assert parse_authors_line(text) == [
        ("Lena Okafor", "Kestrel Inst. of Technology"),
        ("Mateo Ruiz", "Kestrel Institute of Technology"),
    ]


def test_rule_extractor_patterns():
    rules = RuleExtractor(Gazetteer.from_vocabulary(load_vocabulary()))
    chunk = Chunk(
        id="X#1",
        paper_id="X",
        kind="body",
        context="t",
        text="We propose PathWeaver for multi-hop QA. We evaluate PathWeaver on SciHop-QA, where it outperforms HELIX. "
        "PathWeaver builds on GlyphBERT.",
    )
    t = _triples(rules.extract(chunk))
    assert (THIS_PAPER, "PROPOSES", "PathWeaver") in t
    assert (THIS_PAPER, "ADDRESSES", "multi-hop question answering") in t  # alias resolved
    assert ("PathWeaver", "EVALUATED_ON", "SciHopQA") in t  # hyphen variant normalised
    assert ("PathWeaver", "OUTPERFORMS", "HELIX") in t
    assert ("PathWeaver", "EXTENDS", "GlyphBERT") in t
    assert ("HELIX", "EVALUATED_ON", "SciHopQA") not in t  # outperform objects are not evaluated


def test_entity_resolution_merges_variants_but_not_namesakes():
    res = EntityResolver().resolve(
        [
            ("Author", "Lena Okafor"),
            ("Author", "L. Okafor"),
            ("Author", "Mei Tanaka"),
            ("Author", "Kenji Tanaka"),
            ("Author", "K. Tanaka"),
            ("Institution", "Kestrel Institute of Technology"),
            ("Institution", "Kestrel Inst. of Technology"),
            ("Institution", "Marisol Institue for Data Science"),  # typo
            ("Institution", "Marisol Institute for Data Science"),
            ("Institution", "Halden Research Lab"),
            ("Institution", "Halden Research Laboratory"),
            ("Institution", "Ardent Labs"),
        ]
    )
    assert res.resolve("Author", "L. Okafor") == "Lena Okafor"
    assert res.resolve("Author", "K. Tanaka") == "Kenji Tanaka"
    assert res.resolve("Author", "Mei Tanaka") == "Mei Tanaka"  # namesake kept apart
    assert res.resolve("Institution", "Kestrel Inst. of Technology") == "Kestrel Institute of Technology"
    assert res.resolve("Institution", "Marisol Institue for Data Science") == "Marisol Institute for Data Science"
    assert res.resolve("Institution", "Halden Research Lab") == "Halden Research Laboratory"
    assert res.resolve("Institution", "Ardent Labs") == "Ardent Labs"


def test_ambiguous_initial_is_not_merged():
    res = EntityResolver().resolve([("Author", "Mei Tanaka"), ("Author", "Mina Tanaka"), ("Author", "M. Tanaka")])
    assert res.resolve("Author", "M. Tanaka") == "M. Tanaka"


def test_graph_has_lifted_multi_hop_relations(engine):
    g = engine.graph
    assert len([n for n in g.nodes.values() if n.type == "Author"]) == 18  # 21 surface forms -> 18 people
    lattice = g.find("LatticeRAG")
    medlink = g.find("MedLinkQA")
    mori = g.find("Aiko Mori")
    assert ("method:latticerag", "EVALUATED_ON", "dataset:medlinkqa") in g.edges
    assert (mori.id, "CREATED", medlink.id) in g.edges
    assert g.edges[(lattice.id, "EVALUATED_ON", medlink.id)].papers == {"P07"}
    # survey papers mention methods but do not create EVALUATED_ON edges for them
    assert not any(e.rel == "EVALUATED_ON" and e.papers == {"P24"} for e in g.edges.values())


def test_communities_cover_all_entities(engine):
    assigned = {n.id for n in engine.graph.entity_nodes() if n.community is not None}
    assert assigned == {n.id for n in engine.graph.entity_nodes()}
    assert engine.communities and all(c["summary"] for c in engine.communities)


def test_incremental_ingest_appends_paper(engine):
    from graphrag.engine import GraphRAGEngine
    from graphrag.llm import LLMClient

    e = GraphRAGEngine.from_sample(llm=LLMClient(offline=True))
    new = Paper(
        id="P31",
        title="Transferring Linkers to Astrophysics",
        authors=[{"name": "Aiko Mori", "affiliation": "Tamsin College"}],
        abstract="We revisit Thimble in astrophysics. We evaluate Thimble on OrbitQA.",
    )
    stats = e.ingest([new], append=True)
    assert stats["papers"] == 31
    assert ("method:thimble", "EVALUATED_ON", "dataset:orbitqa") in e.graph.edges
