"""Entity resolution: string normalisation + blocking + fuzzy matching + union-find.

Surface forms like "L. Okafor" / "Lena Okafor", "Kestrel Inst. of Technology" /
"Kestrel Institute of Technology", or a typo such as "Marisol Institue for Data Science"
must collapse to one node, while "Mei Tanaka" and "Kenji Tanaka" must stay apart.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .text import key, strip_accents

_INST_ABBREV = {
    "univ": "university",
    "uni": "university",
    "inst": "institute",
    "lab": "laboratory",
    "labs": "laboratory",
    "laboratories": "laboratory",
    "dept": "department",
    "tech": "technology",
    "natl": "national",
    "&": "and",
}
_INST_STOP = {"the", "of", "for", "and"}
_GENERIC_SUFFIX = re.compile(r"\b(?:model|method|framework|system|approach|dataset|benchmark|corpus|retriever|encoder)s?$", re.I)


def normalize_institution(name: str) -> str:
    toks = re.findall(r"[a-z0-9&]+", strip_accents(name).lower())
    return " ".join(_INST_ABBREV.get(t, t) for t in toks if t not in {"the"})


def normalize_artifact(name: str) -> str:
    """Methods/datasets/tasks: drop generic trailing nouns ("HELIX retriever" -> "helix")."""
    return key(_GENERIC_SUFFIX.sub("", name.strip()).strip() or name)


def split_person(name: str) -> tuple[str, str]:
    """Return (first-name key, last-name key). Initials keep their trailing dot as a marker."""
    parts = strip_accents(name).replace(",", " ").split()
    if not parts:
        return "", ""
    if len(parts) == 1:
        return "", key(parts[0])
    first = parts[0].lower()
    return (first if first.endswith(".") or len(first) == 1 else key(first)), key(parts[-1])


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


@dataclass
class ResolutionResult:
    canonical: dict[tuple[str, str], str] = field(default_factory=dict)  # (type, surface) -> canonical
    clusters: dict[tuple[str, str], list[str]] = field(default_factory=dict)  # (type, canonical) -> surfaces

    def resolve(self, etype: str, surface: str) -> str:
        return self.canonical.get((etype, surface), surface)

    @property
    def merges(self) -> list[dict]:
        return [{"type": t, "canonical": c, "aliases": sorted(s)} for (t, c), s in sorted(self.clusters.items()) if len(s) > 1]


class EntityResolver:
    def __init__(self, inst_threshold: float = 0.92, artifact_threshold: float = 0.9, first_name_threshold: float = 0.85):
        self.inst_threshold = inst_threshold
        self.artifact_threshold = artifact_threshold
        self.first_name_threshold = first_name_threshold

    def resolve(self, mentions: list[tuple[str, str]]) -> ResolutionResult:
        """`mentions` is a list of (type, surface) pairs, duplicates allowed (frequency matters)."""
        freq = Counter(mentions)
        by_type: dict[str, list[str]] = defaultdict(list)
        for etype, surface in freq:
            by_type[etype].append(surface)

        result = ResolutionResult()
        for etype, surfaces in by_type.items():
            uf = UnionFind()
            for s in surfaces:
                uf.find(s)
            if etype == "Author":
                self._link_people(surfaces, uf)
            elif etype == "Institution":
                self._link_fuzzy(surfaces, uf, normalize_institution, self.inst_threshold)
            else:
                self._link_fuzzy(surfaces, uf, normalize_artifact, self.artifact_threshold)

            groups: dict[str, list[str]] = defaultdict(list)
            for s in surfaces:
                groups[uf.find(s)].append(s)
            for members in groups.values():
                canon = self._choose_canonical(etype, members, freq)
                result.clusters[(etype, canon)] = sorted(members)
                for m in members:
                    result.canonical[(etype, m)] = canon
        return result

    @staticmethod
    def _choose_canonical(etype: str, members: list[str], freq: Counter) -> str:
        def rank(s: str):
            is_initial = etype == "Author" and split_person(s)[0].endswith(".")
            return (not is_initial, freq[(etype, s)], len(s), s)

        return max(members, key=rank)

    def _link_fuzzy(self, surfaces, uf: UnionFind, norm, threshold: float) -> None:
        normed = {s: norm(s) for s in surfaces}
        ordered = sorted(surfaces)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1 :]:
                na, nb = normed[a], normed[b]
                if na == nb:
                    uf.union(a, b)
                elif min(len(na), len(nb)) >= 5 and similarity(na, nb) >= threshold:
                    ta, tb = set(na.split()) - _INST_STOP, set(nb.split()) - _INST_STOP
                    # guard: fuzzy merges must still share most content tokens
                    if not ta or not tb or len(ta & tb) / len(ta | tb) >= 0.5 or " " not in na:
                        uf.union(a, b)

    def _link_people(self, surfaces, uf: UnionFind) -> None:
        blocks: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for s in surfaces:
            first, last = split_person(s)
            blocks[last].append((s, first))
        for members in blocks.values():
            full = [(s, f) for s, f in members if f and not f.endswith(".")]
            initials = [(s, f) for s, f in members if f.endswith(".")]
            # full names: exact first-name key or near-identical spelling ("Rafael"/"Raphael")
            for i, (a, fa) in enumerate(full):
                for b, fb in full[i + 1 :]:
                    if fa == fb or (fa[0] == fb[0] and similarity(fa, fb) >= self.first_name_threshold):
                        uf.union(a, b)
            # initials attach only when exactly one distinct full person is compatible
            for s, f in initials:
                letter = f[0]
                compatible = {uf.find(a) for a, fa in full if fa.startswith(letter)}
                if len(compatible) == 1:
                    uf.union(s, next(iter(compatible)))
