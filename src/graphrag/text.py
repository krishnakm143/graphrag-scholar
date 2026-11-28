"""Small text utilities shared across the pipeline (no external NLP dependency)."""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-.@][A-Za-z0-9]+)*")  # possessive 's splits off
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_ABBREV = ("e.g.", "i.e.", "et al.", "vs.", "Univ.", "Inst.", "Dr.", "Prof.")


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def key(text: str) -> str:
    """Matching key: accent-free, lowercase, alphanumerics only ("SciHop-QA" == "scihopqa")."""
    return re.sub(r"[^a-z0-9]", "", strip_accents(text).lower())


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def token_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def split_sentences(text: str) -> list[str]:
    """Regex sentence splitter that protects common abbreviations."""
    protected = text
    for i, abbr in enumerate(_ABBREV):
        protected = protected.replace(abbr, f"\x00{i}\x00")
    parts = [p.strip() for p in _SENT_RE.split(protected) if p.strip()]
    restored = []
    for p in parts:
        for i, abbr in enumerate(_ABBREV):
            p = p.replace(f"\x00{i}\x00", abbr)
        restored.append(p)
    return restored
