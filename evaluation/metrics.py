"""Deterministic, reference-based evaluation; not a general entailment judge."""
import re

from services.citations import ABSTENTION, CITATION, audit_answer, citation_label, answer_units


def retrieval_metrics(ranked_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("k must be positive")
    relevant = set(relevant_ids)
    if not relevant:
        return None  # Recall/MRR are undefined for unanswerable queries.
    ids = list(dict.fromkeys(ranked_ids))[:k]
    hits = set(ids) & relevant
    reciprocal_rank = next((1 / rank for rank, item in enumerate(ids, 1)
                            if item in relevant), 0.0)
    return {"recall": len(hits) / len(relevant), "mrr": reciprocal_rank,
            "precision": len(hits) / k, "hit": float(bool(hits))}


def normalize(text):
    return " ".join(re.findall(r"\w+(?:[.,]\d+)?", text.casefold()))


def contains(text, phrase):
    return " " + normalize(phrase) + " " in " " + normalize(text) + " "


def answer_metrics(answer, results, expected_facts, answerable=True):
    """Measure whether annotated facts occur in answer AND correctly cited evidence.

    A supported expected fact requires a matching phrase in the answer and an
    allowed source containing the annotated evidence quote. This measures gold
    fact support/coverage only; unsupported additional claims require review.
    """
    allowed = {citation_label(result) for result in results}
    audit = audit_answer(answer, allowed)
    if not answerable:
        return {"correct_abstention": float(answer.strip() == ABSTENTION),
                "citation_valid": float(audit.valid)}
    # Match each fact to a cited sentence, not just any citation in the answer.
    units = [(CITATION.sub("", unit), {m.group() for m in CITATION.finditer(unit)})
             for unit in answer_units(answer)]
    chunks = {result.chunk.chunk_id: result for result in results}
    hits = supported = 0
    for fact in expected_facts:
        matching = [citations for unit, citations in units
                    if any(contains(unit, alias) for alias in fact["aliases"])]
        hits += bool(matching)
        supported += bool(audit.valid and any(
            chunk_id in chunks and citation_label(chunks[chunk_id]) in citations
            and contains(chunks[chunk_id].chunk.text, quote)
            for citations in matching for chunk_id, quote in fact["evidence"].items()
        ))
    count = len(expected_facts)
    return {"gold_fact_recall": hits / count if count else 0.0,
            "grounded_gold_fact_recall": supported / count if count else 0.0,
            "citation_valid": float(audit.valid),
            "citation_coverage": audit.coverage,
            "abstained": float(audit.abstained)}
