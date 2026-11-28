import pytest
from fastapi.testclient import TestClient

from graphrag import api
from graphrag.cli import main as cli_main


@pytest.fixture(scope="module")
def client(engine):
    api._engine = engine  # reuse the session engine instead of rebuilding
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["papers"] >= 30 and body["llm_mode"] == "offline-heuristic"


def test_query_hybrid_returns_answer_citations_and_timings(client):
    r = client.post("/query", json={"question": "Which institution created the dataset that MERIDIAN was evaluated on?", "mode": "hybrid"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Marisol Institute for Data Science"
    assert "P06" in body["citations"] and "P14" in body["citations"]
    assert body["route"] == "hybrid" and body["hop_type"] == "multi"
    assert {t["node"] for t in body["timings_ms"]} >= {"analyze_query", "fuse", "synthesize", "verify_citations", "answer"}
    assert all(t["ms"] >= 0 for t in body["timings_ms"])


def test_query_validation(client):
    assert client.post("/query", json={"question": "hi", "mode": "hybrid"}).status_code == 422
    assert client.post("/query", json={"question": "Who made HELIX?", "mode": "magic"}).status_code == 422


def test_entity_lookup_by_alias(client):
    r = client.get("/graph/entity/K. Tanaka")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "Kenji Tanaka" and "K. Tanaka" in body["aliases"]
    assert any(rel["relation"] == "PROPOSED" and rel["node"]["name"] == "PathWeaver" for rel in body["relations"])
    assert client.get("/graph/entity/Nonexistent Person Xyz").status_code == 404


def test_graph_export_and_pipeline(client):
    data = client.get("/graph/export").json()
    ids = {n["id"] for n in data["nodes"]}
    assert data["links"] and all(link["source"] in ids and link["target"] in ids for link in data["links"])
    assert data["communities"]
    mermaid = client.get("/graph/pipeline").text
    assert "verify_citations" in mermaid and "graph_traverse" in mermaid
    assert client.get("/viz").status_code == 200


def test_ingest_custom_papers_then_reset(client):
    paper = {
        "id": "X1",
        "title": "Zephyr: A Toy Retriever",
        "authors": [{"name": "Ada Quill", "affiliation": "Example Institute"}],
        "abstract": "We propose HELIX-free retrieval. We evaluate TERN on OrbitQA.",
    }
    r = client.post("/ingest", json={"papers": [paper], "append": True})
    assert r.status_code == 200 and r.json()["papers"] == 31
    assert client.get("/graph/entity/Ada Quill").status_code == 200
    r = client.post("/ingest", json={})
    assert r.json()["papers"] == 30
    assert client.get("/graph/entity/Ada Quill").status_code == 404


def test_cli_query(capsys):
    assert cli_main(["query", "Which encoder does Thimble build on?", "--mode", "graph"]) == 0
    out = capsys.readouterr().out
    assert "GlyphBERT" in out and "timings:" in out
