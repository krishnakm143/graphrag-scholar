"""Corpus loading and chunking."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from .schemas import Chunk, Paper
from .text import split_sentences

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def data_dir() -> Path:
    """Sample data lives in the repo's data/ folder (also copied into the Docker image)."""
    import os

    return Path(os.getenv("GRAPHRAG_DATA_DIR", DATA_DIR))


def load_papers(path: Path | None = None) -> list[Paper]:
    path = path or data_dir() / "papers.json"
    return [Paper.model_validate(p) for p in json.loads(Path(path).read_text())]


def load_vocabulary(path: Path | None = None) -> dict[str, list[dict]]:
    path = path or data_dir() / "vocabulary.yaml"
    return yaml.safe_load(Path(path).read_text())


def load_questions(path: Path | None = None) -> list[dict]:
    path = path or data_dir() / "eval_questions.yaml"
    return yaml.safe_load(Path(path).read_text())


def chunk_paper(paper: Paper, sentences_per_chunk: int = 2) -> list[Chunk]:
    """Header chunk (title + authors/affiliations) followed by sentence-window body chunks.

    Every chunk carries the paper title as a contextual header so that a body chunk such as
    "We evaluate it on X" is still retrievable by the paper's name.
    """
    rendered = paper.render()
    header_text, _, _ = rendered.partition("\n\n")
    chunks = [Chunk(id=f"{paper.id}#0", paper_id=paper.id, kind="header", text=header_text, context=paper.title)]
    sentences = split_sentences(paper.abstract)
    for i in range(0, len(sentences), sentences_per_chunk):
        chunks.append(
            Chunk(
                id=f"{paper.id}#{len(chunks)}",
                paper_id=paper.id,
                kind="body",
                text=" ".join(sentences[i : i + sentences_per_chunk]),
                context=paper.title,
            )
        )
    return chunks


def chunk_corpus(papers: list[Paper], sentences_per_chunk: int = 2) -> list[Chunk]:
    return [c for p in papers for c in chunk_paper(p, sentences_per_chunk)]
