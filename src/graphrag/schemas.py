"""Typed data model shared by ingestion, retrieval, synthesis and the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EntityType = Literal["Author", "Institution", "Method", "Dataset", "Task"]
ENTITY_TYPES: tuple[str, ...] = ("Author", "Institution", "Method", "Dataset", "Task")

# Chunk-level relations an extractor may emit. Heads may be the placeholder THIS_PAPER,
# which the graph builder "lifts" onto the paper's authors / proposed methods.
RawRelation = Literal[
    "AUTHORED_BY",  # THIS_PAPER -> Author
    "AFFILIATED_WITH",  # Author -> Institution
    "PROPOSES",  # THIS_PAPER -> Method
    "INTRODUCES",  # THIS_PAPER -> Dataset
    "EVALUATED_ON",  # Method|THIS_PAPER -> Dataset
    "ADDRESSES",  # THIS_PAPER -> Task
    "OUTPERFORMS",  # Method|THIS_PAPER -> Method
    "EXTENDS",  # Method|THIS_PAPER -> Method
]

# Entity-level relations stored in the knowledge graph (after lifting).
GraphRelation = Literal[
    "AFFILIATED_WITH",  # Author -> Institution
    "PROPOSED",  # Author -> Method
    "CREATED",  # Author -> Dataset
    "EVALUATED_ON",  # Method -> Dataset
    "APPLIED_TO",  # Method -> Task
    "BENCHMARK_FOR",  # Dataset -> Task
    "OUTPERFORMS",  # Method -> Method
    "EXTENDS",  # Method -> Method
]
GRAPH_RELATIONS: tuple[str, ...] = (
    "AFFILIATED_WITH",
    "PROPOSED",
    "CREATED",
    "EVALUATED_ON",
    "APPLIED_TO",
    "BENCHMARK_FOR",
    "OUTPERFORMS",
    "EXTENDS",
)
THIS_PAPER = "THIS_PAPER"

Mode = Literal["vector", "graph", "hybrid"]
RequestMode = Literal["vector", "graph", "hybrid", "auto"]


# ---------------------------------------------------------------- corpus
class Author(BaseModel):
    name: str
    affiliation: str = ""


class Paper(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_\-]{1,32}$")
    title: str
    year: int | None = None
    venue: str = ""
    authors: list[Author] = Field(default_factory=list)
    abstract: str

    def render(self) -> str:
        """Plain-text form fed to extractors: what a PDF-to-text step would give you."""
        authors = "; ".join(f"{a.name} ({a.affiliation})" if a.affiliation else a.name for a in self.authors)
        return f"Title: {self.title}\nAuthors: {authors}\nYear: {self.year or ''}\n\n{self.abstract}"


class Chunk(BaseModel):
    id: str
    paper_id: str
    kind: Literal["header", "body"]
    text: str  # what extraction runs on
    context: str  # contextual header (paper title) prepended for embedding

    @property
    def embed_text(self) -> str:
        return f"{self.context}\n{self.text}"


# ------------------------------------------------- extraction (LLM schema)
class ExtractedEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    type: EntityType


class ExtractedRelation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    head: str = Field(description="Entity name, or THIS_PAPER for the paper being described")
    relation: RawRelation
    tail: str


class ExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relations: list[ExtractedRelation] = Field(default_factory=list)


# -------------------------------------------------- query planning (LLM)
class QueryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed_entities: list[str] = Field(default_factory=list, description="Named entities mentioned in the question")
    target_type: Literal["Author", "Institution", "Method", "Dataset", "Task", "Any"] = "Any"
    relation_hints: list[GraphRelation] = Field(default_factory=list)


class CommunitySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    summary: str


class SynthesizedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str
    cited_papers: list[str] = Field(default_factory=list)
    reasoning: str = ""


# ------------------------------------------------------------ retrieval
class ChunkHit(BaseModel):
    chunk_id: str
    paper_id: str
    score: float
    text: str


class PathHit(BaseModel):
    nodes: list[str]  # node display names
    relations: list[str]  # e.g. "EVALUATED_ON>" (forward) or "<CREATED" (reverse)
    papers: list[str]
    score: float

    def render(self) -> str:
        out = self.nodes[0]
        for rel, node in zip(self.relations, self.nodes[1:], strict=True):
            out += f" -[{rel.strip('<>')}]-> " if rel.endswith(">") else f" <-[{rel.strip('<>')}]- "
            out += node
        return out


class Candidate(BaseModel):
    name: str
    type: str
    score: float


class RetrievalResult(BaseModel):
    mode: Mode
    plan: QueryPlan
    seeds: list[str] = Field(default_factory=list)
    papers: list[str] = Field(default_factory=list)  # ranked supporting papers
    chunks: list[ChunkHit] = Field(default_factory=list)
    paths: list[PathHit] = Field(default_factory=list)
    candidates: list[Candidate] = Field(default_factory=list)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: RequestMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    question: str
    mode: RequestMode
    route: Mode
    hop_type: Literal["single", "multi"]
    answer: str
    citations: list[str]
    reasoning: str
    llm_mode: str
    verification: dict
    retries: int = 0
    timings_ms: list[dict] = Field(default_factory=list)
    retrieval: RetrievalResult


class IngestRequest(BaseModel):
    papers: list[Paper] | None = Field(default=None, description="Papers to ingest; omit to reload the sample corpus")
    append: bool = Field(default=False, description="Add to the current corpus instead of replacing it")
