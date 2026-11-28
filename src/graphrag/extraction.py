"""Entity + relation extraction.

Two interchangeable extractors produce the same `ExtractionResult` per chunk:

* `RuleExtractor` - deterministic, offline. Open-vocabulary parsing of the "Authors:" line
  (names + affiliations) plus a gazetteer over a controlled vocabulary of methods, datasets
  and tasks, combined with trigger-phrase patterns ("we propose X", "evaluated on Y",
  "X outperforms Z", "builds on W").
* `LLMExtractor` - Claude structured output with the rule extractor as its fallback, so a
  missing key, network error or schema drift degrades to the offline path instead of failing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .llm import LLMClient
from .schemas import THIS_PAPER, Chunk, ExtractedEntity, ExtractedRelation, ExtractionResult
from .text import key, split_sentences, token_spans

log = logging.getLogger(__name__)

HONORIFICS = re.compile(r"^(?:dr|prof|professor|mr|ms|mrs)\.?\s+", re.I)
AUTHOR_ITEM = re.compile(r"\s*([^;()]+?)\s*(?:\(([^)]*)\))?\s*(?:;|$)")

PROPOSE_RE = re.compile(r"\bwe\s+(?:propose|present|introduce|describe|release|construct|curate|develop)\b", re.I)
OUTPERFORM_RE = re.compile(r"\b(?:outperform\w*|surpass\w*|improves?\s+over|beats?)\b", re.I)
EXTEND_RE = re.compile(r"\b(?:extends?|extending|builds?\s+on|built\s+on|based\s+on)\b", re.I)
EVAL_RE = re.compile(r"\b(?:evaluat\w*|benchmark\w*|experiments?|tested|compare|results)\b", re.I)


@dataclass(frozen=True)
class Mention:
    canonical: str
    type: str
    surface: str
    start: int
    end: int


class Gazetteer:
    """Greedy longest-match lookup of known entity names (by normalised key) in free text."""

    def __init__(self, max_ngram: int = 6):
        self.max_ngram = max_ngram
        self._index: dict[str, tuple[str, str]] = {}

    @classmethod
    def from_vocabulary(cls, vocab: dict[str, list[dict]]) -> Gazetteer:
        g = cls()
        for etype, entries in vocab.items():
            for entry in entries:
                g.add(entry["name"], etype)
                for alias in entry.get("aliases", []) or []:
                    g.add(alias, etype, canonical=entry["name"])
        return g

    def add(self, surface: str, etype: str, canonical: str | None = None) -> None:
        k = key(surface)
        if len(k) >= 3:
            self._index.setdefault(k, (canonical or surface, etype))

    def __contains__(self, surface: str) -> bool:
        return key(surface) in self._index

    def lookup(self, surface: str) -> tuple[str, str] | None:
        return self._index.get(key(surface))

    def find(self, text: str, types: set[str] | None = None) -> list[Mention]:
        spans = token_spans(text)
        out: list[Mention] = []
        i = 0
        while i < len(spans):
            hit = None
            for n in range(min(self.max_ngram, len(spans) - i), 0, -1):
                start, end = spans[i][1], spans[i + n - 1][2]
                entry = self._index.get(key(text[start:end]))
                if entry and (types is None or entry[1] in types):
                    hit = (n, Mention(entry[0], entry[1], text[start:end], start, end))
                    break
            if hit:
                out.append(hit[1])
                i += hit[0]
            else:
                i += 1
        return out


def clean_person(name: str) -> str:
    return re.sub(r"\s+", " ", HONORIFICS.sub("", name.strip())).strip(" ,")


def parse_authors_line(text: str) -> list[tuple[str, str]]:
    line = next((ln for ln in text.splitlines() if ln.lower().startswith("authors:")), "")
    body = line.split(":", 1)[1] if ":" in line else ""
    out = []
    for m in AUTHOR_ITEM.finditer(body):
        name = clean_person(m.group(1) or "")
        if name:
            out.append((name, (m.group(2) or "").strip()))
    return out


class RuleExtractor:
    name = "rules"

    def __init__(self, gazetteer: Gazetteer):
        self.gazetteer = gazetteer

    def extract(self, chunk: Chunk) -> ExtractionResult:
        return self._header(chunk) if chunk.kind == "header" else self._body(chunk)

    def _header(self, chunk: Chunk) -> ExtractionResult:
        res = ExtractionResult()
        for name, aff in parse_authors_line(chunk.text):
            res.entities.append(ExtractedEntity(name=name, type="Author"))
            res.relations.append(ExtractedRelation(head=THIS_PAPER, relation="AUTHORED_BY", tail=name))
            if aff:
                res.entities.append(ExtractedEntity(name=aff, type="Institution"))
                res.relations.append(ExtractedRelation(head=name, relation="AFFILIATED_WITH", tail=aff))
        return res

    def _body(self, chunk: Chunk) -> ExtractionResult:
        res = ExtractionResult()
        seen_entities: set[tuple[str, str]] = set()
        rels: list[tuple[str, str, str]] = []
        for sent in split_sentences(chunk.text):
            mentions = self.gazetteer.find(sent, {"Method", "Dataset", "Task"})
            for m in mentions:
                if (m.canonical, m.type) not in seen_entities:
                    seen_entities.add((m.canonical, m.type))
                    res.entities.append(ExtractedEntity(name=m.canonical, type=m.type))
            methods = [m for m in mentions if m.type == "Method"]
            datasets = [m for m in mentions if m.type == "Dataset"]

            # "We propose/introduce X": first Method/Dataset right after the trigger.
            for trig in PROPOSE_RE.finditer(sent):
                after = [m for m in mentions if m.start >= trig.end() and m.type != "Task"]
                if after and after[0].start - trig.end() <= 40:
                    rel = "PROPOSES" if after[0].type == "Method" else "INTRODUCES"
                    rels.append((THIS_PAPER, rel, after[0].canonical))

            objects: set[str] = set()
            for pattern, rel in ((OUTPERFORM_RE, "OUTPERFORMS"), (EXTEND_RE, "EXTENDS")):
                for trig in pattern.finditer(sent):
                    subj = [m.canonical for m in methods if m.end <= trig.start()]
                    obj = [m.canonical for m in methods if m.start >= trig.end()]
                    for o in dict.fromkeys(obj):
                        objects.add(o)
                        for s in dict.fromkeys(subj or [THIS_PAPER]):
                            if s != o:
                                rels.append((s, rel, o))

            if datasets and EVAL_RE.search(sent):
                subj = [m.canonical for m in methods if m.canonical not in objects] or [THIS_PAPER]
                for d in dict.fromkeys(m.canonical for m in datasets):
                    for s in dict.fromkeys(subj):
                        rels.append((s, "EVALUATED_ON", d))

            for t in dict.fromkeys(m.canonical for m in mentions if m.type == "Task"):
                rels.append((THIS_PAPER, "ADDRESSES", t))

        for h, r, t in dict.fromkeys(rels):
            res.relations.append(ExtractedRelation(head=h, relation=r, tail=t))
        return res


EXTRACTION_SYSTEM = """You extract a scholarly knowledge graph from research-paper text.
Entity types: Author, Institution, Method (named models/algorithms/systems), Dataset (named
datasets/benchmarks/corpora), Task (research tasks such as "entity linking").
Relations (use THIS_PAPER as head when the subject is the paper itself / "we"):
- THIS_PAPER AUTHORED_BY Author
- Author AFFILIATED_WITH Institution
- THIS_PAPER PROPOSES Method (a new method contributed by this paper)
- THIS_PAPER INTRODUCES Dataset (a new dataset contributed by this paper)
- Method|THIS_PAPER EVALUATED_ON Dataset
- THIS_PAPER ADDRESSES Task
- Method|THIS_PAPER OUTPERFORMS Method
- Method|THIS_PAPER EXTENDS Method (builds on / based on)
Only extract named entities that literally appear in the text. Copy names exactly as written.
Do not invent relations that the text does not state."""


class LLMExtractor:
    """Claude structured extraction with the rule extractor as a per-chunk fallback."""

    name = "llm"

    def __init__(self, llm: LLMClient, fallback: RuleExtractor, cache_dir: str | None = None):
        self.llm = llm
        self.fallback = fallback
        self.cache_path = Path(cache_dir) / "extractions.json" if cache_dir else None
        self._cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text())
            except (OSError, json.JSONDecodeError):
                self._cache = {}

    def extract(self, chunk: Chunk) -> ExtractionResult:
        if self.llm.offline:
            return self.fallback.extract(chunk)
        ck = hashlib.sha256(f"{self.llm.model}|{chunk.kind}|{chunk.text}".encode()).hexdigest()[:24]
        if ck in self._cache:
            return ExtractionResult.model_validate(self._cache[ck])
        prompt = f"Paper title: {chunk.context}\nChunk type: {chunk.kind}\n\nText:\n{chunk.text}"
        result = self.llm.structured(EXTRACTION_SYSTEM, prompt, ExtractionResult, fallback=lambda: self.fallback.extract(chunk))
        self._cache[ck] = result.model_dump()
        return result

    def flush(self) -> None:
        if self.cache_path and self._cache:
            os.makedirs(self.cache_path.parent, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache))
