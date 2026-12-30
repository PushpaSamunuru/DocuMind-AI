"""Validate citation identity, not semantic entailment."""
import re
from dataclasses import dataclass

ABSTENTION = "I could not find that information in the uploaded documents."
CITATION = re.compile(r"\[(?P<document>[^\[\]\n]+), Page (?P<page>[1-9]\d*)\]")


@dataclass(frozen=True)
class CitationAudit:
    valid: bool
    abstained: bool
    citations: tuple[str, ...]
    unknown: tuple[str, ...]
    coverage: float


def citation_label(result):
    return f"[{result.chunk.document_name}, Page {result.chunk.page_number}]"


def answer_units(answer):
    """Approximate sentence/bullet segmentation while protecting citation text."""
    labels = []
    def protect(match):
        labels.append(match.group())
        return f"\ue000{len(labels)-1}\ue001"
    protected = CITATION.sub(protect, answer.replace("\ue000", "").replace("\ue001", ""))
    protected = re.sub(r"([.!?])[ \t]+((?:\ue000\d+\ue001[ \t]*)+)", r" \2\1 ", protected)
    protected = re.sub(r"(?m)^[ \t]*\d+[.)][ \t]+", "", protected)
    raw_units = re.split(r"\n+|(?<=[.!?])\s+", protected)
    return [
        re.sub(r"\ue000(\d+)\ue001", lambda m: labels[int(m.group(1))], unit.strip())
        for unit in raw_units if unit.strip()
    ]


def audit_answer(answer, allowed_labels):
    """Coverage is a heuristic: fraction of sentence/bullet units with citations."""
    answer = answer.strip()
    if answer == ABSTENTION:
        return CitationAudit(True, True, (), (), 1.0)
    citations = tuple(match.group() for match in CITATION.finditer(answer))
    allowed = set(allowed_labels)
    unknown = tuple(dict.fromkeys(c for c in citations if c not in allowed))
    units = answer_units(answer)
    covered = sum(bool(CITATION.search(u)) for u in units)
    coverage = covered / len(units) if units else 0.0
    return CitationAudit(bool(citations) and not unknown and coverage == 1.0,
                         False, citations, unknown, coverage)
