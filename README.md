# GraphRAG Scholar

**Knowledge-graph RAG for multi-hop questions over research papers.** It extracts a scholarly knowledge graph from paper text, resolves duplicate entities, and answers questions like *"Where do the creators of the dataset LatticeRAG was evaluated on work?"* by walking typed paths through the graph. Every answer cites the papers it came from, and those citations are checked before the answer is returned.

[![CI](https://github.com/krishnakm143/graphrag-scholar/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakm143/graphrag-scholar/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-6f42c1)

> **LLM providers:** set `GROQ_API_KEY` (free tier, `openai/gpt-oss-120b`, used first) or `ANTHROPIC_API_KEY` (Claude). `LLM_PROVIDER` picks one, `LLM_OFFLINE=1` forces offline. The Claude instructions below apply to either key.

## Why this matters

Vector RAG retrieves passages that *look like* the question. That works for lookups ("Who proposed PathWeaver?"). It breaks when the answer is spread across documents: the passage that names the answer usually has no words in common with the question. Literature review, due diligence and research intelligence are full of these questions. On this project's benchmark, vector-only RAG answers **38%** of multi-hop questions correctly. Graph and hybrid retrieval answer **100%** of them, and recall of the supporting papers goes from 0.52 to about 1.00 at k=3. The evaluation section explains why the 100% is optimistic and gives the honest caveats.

## Features

- **Ingestion pipeline**: sentence-window chunking with contextual headers. Entity and relation extraction uses Claude structured output, with a deterministic rule-based fallback (open-vocabulary author/affiliation parsing plus a controlled-vocabulary gazetteer and trigger patterns). Results are cached on disk in online mode.
- **Entity resolution**: string normalization, blocking by type and surname, fuzzy matching and union-find. `L. Okafor` merges with `Lena Okafor`. `Kestrel Inst. of Technology` merges with `Kestrel Institute of Technology`. The typo `Marisol Institue …` is fixed. `Mei Tanaka` and `Kenji Tanaka` stay separate, and an ambiguous `M. Tanaka` is left unmerged.
- **Relation lifting**: chunk-level facts (`THIS_PAPER PROPOSES HELIX`, `THIS_PAPER AUTHORED_BY Okafor`) become entity-level edges (`Okafor PROPOSED HELIX`). Every edge stores the papers that support it.
- **Pure-Python property graph** (adjacency lists, alias index, fuzzy lookup), with export to d3 JSON and to an idempotent **Neo4j Cypher** script. Docker Compose includes an optional Neo4j service.
- **Community detection** (weighted label propagation, deterministic seed), with an LLM summary per community and a template fallback.
- **Three retrieval modes plus auto-routing**
  - `vector`: TF-IDF → LSA (TruncatedSVD) chunk embeddings and cosine search.
  - `graph`: seed-entity linking → k-hop simple paths → typed path ranking → candidate aggregation across seeds.
  - `hybrid`: both run in parallel; paper rankings and candidates are fused.
  - `auto`: single-hop questions go to `vector`, multi-hop questions go to `hybrid`.
- **LangGraph query pipeline** with a citation-verification loop. If verification fails, the graph is traversed again with one more hop. Every response includes per-node timings.
- **FastAPI service**, **CLI**, and a **d3 graph explorer** (static HTML) that highlights the evidence paths of a query.
- **Runs fully offline**. Every LLM call has a real heuristic fallback, so CI, the tests and the numbers below need no API key.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        P[papers.json] --> C[Chunker<br/>header + sentence windows]
        C --> X{Extractor}
        X -->|ANTHROPIC_API_KEY| L[Claude structured output<br/>ExtractionResult]
        X -->|offline / failure| R[Rule extractor<br/>gazetteer + patterns]
        L --> ER[Entity resolution<br/>normalize · block · fuzzy · union-find]
        R --> ER
        ER --> LIFT[Relation lifting<br/>THIS_PAPER → entity edges]
        LIFT --> G[(Property graph<br/>edges carry paper provenance)]
        G --> LP[Label propagation<br/>+ community summaries]
        C --> V[(TF-IDF + LSA<br/>vector index)]
    end
    subgraph Serving
        API[FastAPI] --> QP[LangGraph query pipeline]
        CLI[graphrag CLI] --> QP
        QP --> G
        QP --> V
        G --> EXP[/graph/export JSON → d3 explorer<br/>Cypher → Neo4j/]
    end
```

### Query pipeline (LangGraph `StateGraph`)

This diagram comes straight from `graph.get_graph().draw_mermaid()`. `GET /graph/pipeline` serves it live.

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	analyze_query(analyze_query)
	vector_retrieve(vector_retrieve)
	graph_traverse(graph_traverse)
	fuse(fuse)
	synthesize(synthesize)
	verify_citations(verify_citations)
	answer(answer)
	__end__([<p>__end__</p>]):::last
	__start__ --> analyze_query;
	analyze_query -.-> graph_traverse;
	analyze_query -.-> vector_retrieve;
	fuse --> synthesize;
	graph_traverse --> fuse;
	synthesize --> verify_citations;
	vector_retrieve --> fuse;
	verify_citations -.-> answer;
	verify_citations -.-> graph_traverse;
	answer --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| node | what it does |
|---|---|
| `analyze_query` | Plans the query with Claude (`QueryPlan`) or a heuristic fallback: seed entities linked to graph nodes by alias or fuzzy match, the answer type, relation hints, and a **single- vs multi-hop** classification. |
| route | `vector` → `vector_retrieve`; `graph` → `graph_traverse`; `hybrid` → **both in parallel** (fan-out); `auto` → `vector` if single-hop, `hybrid` if multi-hop. |
| `vector_retrieve` | Top-k chunks; papers ranked by best chunk; extractive candidates are the target-typed entities that appear in those chunks. |
| `graph_traverse` | Enumerates simple paths from each seed up to `max_hops` (2 on the first pass). Each path is scored by relation-hint coverage, off-topic edges, length and hub degree. Candidate scores are summed across seeds, which rewards intersection questions. |
| `fuse` | Hybrid only: paper score = 0.7·graph + 0.3·vector; candidates = graph score + 0.1·vector evidence. |
| `synthesize` | Claude answer with `cited_papers`, or an extractive answer: the top candidate(s) plus a greedy minimal set cover of the papers on their evidence paths. |
| `verify_citations` | Every citation must (a) be in the retrieved set and (b) support the claim, meaning it mentions the answer entity or states a fact on the evidence path. In graph modes, (c) the evidence must also cover every relation in the question. If verification fails, the pipeline goes **back to `graph_traverse` with +1 hop**, at most once. |
| `answer` | Drops any citation that is still unsupported and returns the answer, the verification report and `timings_ms`. |

## Quickstart

```bash
git clone https://github.com/krishnakm143/graphrag-scholar && cd graphrag-scholar
make install                       # pip install -e ".[dev]"

# Offline: no key needed (rule extraction + extractive answers)
graphrag query "Where do the creators of the dataset on which LatticeRAG was evaluated work?" --mode hybrid
graphrag query "Who proposed the PathWeaver method?" --mode auto --json
graphrag entity "L. Okafor"
make eval                          # reproduces the tables below
make run                           # API on :8000, graph explorer at http://localhost:8000/viz

# With Claude: LLM extraction, planning, community summaries and answer synthesis
cp .env.example .env && echo "ANTHROPIC_API_KEY=..." >> .env
export $(grep -v '^#' .env | xargs) && graphrag query "..." --mode hybrid
```

Docker:

```bash
docker compose up --build api                      # API + explorer
docker compose --profile neo4j up -d neo4j         # optional Neo4j 5
make neo4j-load                                    # graphrag export --format cypher | cypher-shell
```

## API

| method | path | purpose |
|---|---|---|
| GET | `/health` | status, LLM mode, graph stats |
| POST | `/ingest` | `{papers?: Paper[], append?: bool}`. Rebuilds the graph and returns stats, including entity merges. Omitting `papers` reloads the sample corpus. |
| POST | `/query` | `{question, mode: vector\|graph\|hybrid\|auto, top_k}` → answer, citations, verification, route, `timings_ms`, paths, chunks |
| GET | `/graph/entity/{name}` | entity by any alias (fuzzy), with relations and provenance |
| GET | `/graph/export` | d3 node-link JSON plus communities and their summaries |
| GET | `/graph/communities` | community summaries |
| GET | `/graph/cypher` | Neo4j load script |
| GET | `/graph/pipeline` | Mermaid diagram of the LangGraph pipeline |
| GET | `/viz` | d3 graph explorer |

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "Which institution created the dataset that MERIDIAN was evaluated on?", "mode": "hybrid"}' | jq '{answer, citations, route, retries, timings_ms}'

curl -s localhost:8000/graph/entity/K.%20Tanaka | jq '{name, aliases, relations: [.relations[] | select(.relation=="PROPOSED")]}'

curl -s localhost:8000/ingest -H 'content-type: application/json' -d '{"papers": [{"id": "X1", "title": "...", "authors": [{"name": "Ada Quill", "affiliation": "Example Institute"}], "abstract": "We evaluate TERN on OrbitQA."}], "append": true}'
```

## Sample output

```text
$ graphrag query "Which dataset was created by the authors of the method that NimbusRank outperforms?" --mode hybrid
Q: Which dataset was created by the authors of the method that NimbusRank outperforms?
A: OrbitQA
   citations: P21, P07, P16
   route: hybrid (multi-hop) | retries: 1 | llm: offline-heuristic
   reasoning: Graph path: NimbusRank -[OUTPERFORMS]-> LatticeRAG <-[PROPOSED]- Daniel Achterberg -[CREATED]-> OrbitQA
   top paths:
     +1.53  NimbusRank -[OUTPERFORMS]-> LatticeRAG <-[PROPOSED]- Daniel Achterberg -[CREATED]-> OrbitQA  ['P21', 'P07', 'P16']
     +1.39  NimbusRank <-[PROPOSED]- Clara Montenegro -[CREATED]-> ChemReason  ['P21', 'P12']
     +1.39  NimbusRank <-[PROPOSED]- Rafael Duarte -[CREATED]-> LexiCite  ['P21', 'P10']
   timings: analyze_query=0.3ms, graph_traverse=0.3ms, vector_retrieve=6.6ms, fuse=0.1ms, synthesize=0.1ms,
            verify_citations=0.1ms, graph_traverse=0.8ms, fuse=0.1ms, synthesize=0.1ms, verify_citations=0.1ms, answer=0.0ms
```

In this run, the first pass at 2 hops could not cover all three relations in the question (OUTPERFORMS → PROPOSED → CREATED). `verify_citations` rejected the result, `graph_traverse` ran again with 3 hops, and the timings show both passes. On the same question, vector-only RAG answers `MedLinkQA`: the dataset in the NimbusRank abstract.

Ingestion of the sample corpus (offline): 30 papers → 91 chunks → 216 raw relations → **87 nodes / 422 edges** (18 authors, 8 institutions, 15 methods, 8 datasets, 8 tasks, 30 papers). Entity resolution performs 8 merges, and label propagation finds 14 communities. All of this takes about 1 to 3 seconds.

## Evaluation

The corpus is `data/papers.json`: 30 fictional abstracts. Every person, institution, method, dataset and venue is invented. The abstracts contain deliberate multi-hop links (method → evaluated on dataset → created by author → affiliated with institution) plus distractors: a survey that mentions everything, a re-evaluation paper, namesakes, and surface variants of the same entity. `data/eval_questions.yaml` holds 25 hand-written questions (9 single-hop, 8 two-hop, 8 three-hop), each with gold answers and gold supporting papers.

Metrics:
- **accuracy**: the first-ranked answer entity must be a gold answer. This is strict; listing several names does not earn credit.
- **recall@k**: the fraction of gold supporting papers that appear in the top-k retrieved papers.
- **cite precision**: the share of returned citations that are gold supporting papers.

All numbers come from `python -m graphrag.evaluate --ablations` in **offline mode**: rule-based extraction, heuristic planner, extractive synthesis. They are deterministic.

| mode | subset | n | accuracy | recall@3 | recall@5 | cite precision | retry rate |
|---|---|---|---|---|---|---|---|
| vector | single-hop | 9 | 1.00 | 1.00 | 1.00 | 0.93 | 0.00 |
| vector | **multi-hop** | 16 | **0.38** | **0.52** | 0.55 | 0.75 | 0.00 |
| vector | all | 25 | 0.60 | 0.69 | 0.71 | 0.81 | 0.00 |
| graph | single-hop | 9 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| graph | **multi-hop** | 16 | **1.00** | **1.00** | 1.00 | 0.96 | 0.50 |
| graph | all | 25 | 1.00 | 1.00 | 1.00 | 0.98 | 0.32 |
| hybrid | single-hop | 9 | 1.00 | 1.00 | 1.00 | 0.93 | 0.00 |
| hybrid | **multi-hop** | 16 | **1.00** | **0.97** | 1.00 | 0.96 | 0.50 |
| hybrid | all | 25 | 1.00 | 0.98 | 1.00 | 0.95 | 0.32 |
| auto | all | 25 | 1.00 | 0.98 | 1.00 | 0.95 | 0.32 |

By hop count, vector accuracy is 0.38 on 2-hop and 0.38 on 3-hop questions, and vector recall@3 is 0.56 and 0.48. Graph and hybrid score 1.00 accuracy on both. The verify→re-traverse loop fires on exactly the 8 three-hop questions and on none of the others. The full tables are in `reports/eval_results.md`.

**Ablations** (graph mode, same questions):

| variant | accuracy (all) | accuracy (multi-hop) | accuracy (3-hop) | recall@3 (multi-hop) |
|---|---|---|---|---|
| full pipeline | 1.00 | 1.00 | 1.00 | 1.00 |
| fixed 2 hops (no `verify_citations` loop) | 0.68 | 0.50 | 0.00 | 0.71 |
| untyped path ranking (no relation hints) | 0.52 | 0.31 | 0.00 | 0.68 |

**Read these numbers honestly.** I wrote the questions, the corpus and the offline planner's keyword patterns myself, so the 1.00 for graph mode measures the *pipeline* when questions use the planner's relation vocabulary ("evaluated", "created", "proposed", …). It does not measure open-domain robustness. To probe that, `data/eval_paraphrases.yaml` holds 6 multi-hop questions deliberately phrased outside that vocabulary ("assembled", "beats", "whose benchmark", "what problem"). These were not used for tuning, and offline accuracy on them falls to **0.33** for graph and hybrid and **0.17** for vector. Hybrid still has the best recall@3 (0.92 versus 0.67 for vector). Paraphrase is exactly what the Claude `QueryPlan` step is for (see `test_llm_plan_is_used_when_available`), but I have not measured online accuracy here, because the evaluation must run offline in CI.

## Design decisions & trade-offs

- **Relation lifting through `THIS_PAPER`.** Extractors only state what a single chunk says ("we propose X", "authors: A (inst)"). The builder joins those facts per paper into entity-level edges. This keeps the LLM extraction task local and cacheable, and it makes multi-hop chains short: Method → Dataset → Author → Institution is 3 hops instead of 6 through paper nodes. Paper nodes are kept for provenance and visualization but are excluded from traversal.
- **Every edge carries provenance.** Citations come from the edges on the winning path, not from guessing which passage mattered. A greedy set cover picks the fewest papers that state every hop. For example, it cites P08, which states MedLinkQA's creators and their affiliation, rather than four papers that repeat the affiliation. That one change raised graph cite precision from 0.81 to 0.98.
- **Typed path ranking instead of a learned ranker.** The score rewards covering the question's relation concepts, penalizes off-topic edges, length and hub nodes, and sums across seeds. It is transparent and needs no training data. Its weakness is the paraphrase brittleness measured above.
- **Verification as control flow.** Starting at 2 hops keeps traversal cheap for the common case. Insufficient relation coverage is treated as a failed verification, so the hop expansion is driven by evidence rather than by a fixed depth (see the ablation).
- **Entity resolution is conservative for people.** An initial merges only when exactly one full name is compatible. A false merge corrupts every path through that node; a missed merge only costs recall.
- **LSA over neural embeddings** keeps the project dependency-light and deterministic. Swapping in a sentence-transformer or Qdrant is a change to `VectorIndex` only.
- **An in-memory graph first, Neo4j as an export.** At this scale, Python adjacency lists answer queries in under a millisecond. The Cypher export (MERGE-based and idempotent) gives a path to Neo4j without a running database in tests or CI.

## Project structure

```text
graphrag-scholar/
├── data/
│   ├── papers.json              # 30 synthetic abstracts (fictional people, institutions, methods)
│   ├── vocabulary.yaml          # controlled vocabulary for the offline extractor
│   ├── eval_questions.yaml      # 25 questions with gold answers + supporting papers
│   └── eval_paraphrases.yaml    # 6 out-of-vocabulary paraphrases (robustness probe)
├── src/graphrag/
│   ├── llm.py                   # Claude client with deterministic fallback
│   ├── schemas.py               # Pydantic models (LLM schemas use extra="forbid")
│   ├── corpus.py, text.py       # loading, chunking, normalisation
│   ├── extraction.py            # Gazetteer, RuleExtractor, LLMExtractor (+ disk cache)
│   ├── resolution.py            # entity resolution (normalise, block, fuzzy, union-find)
│   ├── ingest.py                # relation lifting -> property graph
│   ├── graph.py                 # PropertyGraph, JSON + Cypher export
│   ├── communities.py           # label propagation + summaries
│   ├── vector.py                # TF-IDF / LSA index
│   ├── retrieval.py             # planning, entity linking, traversal, fusion
│   ├── synthesis.py             # answer synthesis + citation verification
│   ├── pipeline.py              # LangGraph StateGraph
│   ├── engine.py                # GraphRAGEngine facade
│   ├── evaluate.py              # metrics, ablations
│   ├── api.py, cli.py           # FastAPI app, `graphrag` CLI
│   ├── neo4j_sink.py            # optional Neo4j driver push
│   └── static/index.html        # d3 graph explorer
├── tests/                       # 34 offline tests (ingestion, ER, routing, retrieval, API, CLI)
├── reports/                     # evaluation outputs
├── Dockerfile, docker-compose.yml, Makefile, .github/workflows/ci.yml
```

## Roadmap

- Measure online (Claude) extraction and planning against the offline baseline, including on the paraphrase set.
- Use community summaries for "global" questions (map-reduce over communities, as in Microsoft GraphRAG).
- Direction-aware relation hints ("outperforms X" versus "outperformed by X") and a small learned path ranker.
- PDF ingestion and a larger, real open-access corpus (for example, arXiv abstracts) with model-based entity resolution.
- A Neo4j-backed `GraphStore` implementation behind the same interface, plus Qdrant for vectors.

## License

MIT © 2026 Udit Mishra
