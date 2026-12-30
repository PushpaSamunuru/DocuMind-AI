# Verified benchmark — December 30, 2026

The [real-model GitHub Actions run](https://github.com/PushpaSamunuru/DocuMind-AI/actions/runs/52684052211) completed successfully on evaluation commit `6c0f1498adfcd9efac5665e4bcef1cee3d7ebbbe`. The original JSON reports are preserved in [evaluation/results](../evaluation/results/); the run's [temporary artifact](https://github.com/PushpaSamunuru/DocuMind-AI/actions/runs/52684052211/artifacts/18212813607) also contains the six example PDFs.

## Scope and environment

- Six synthetic PDFs with twelve pages and twelve extracted chunks.
- Twelve questions: ten answerable (thirteen annotated gold facts) and two intentionally unanswerable.
- Real `all-MiniLM-L6-v2` embeddings, PostgreSQL/pgvector, Redis, and `cross-encoder/ms-marco-MiniLM-L-6-v2`; no test doubles.
- Real `gemma3:4b` generation via Ollama.
- GitHub-hosted Linux CPU runner (four available CPUs); package versions and per-query results are in the JSON reports.

## Retrieval results (k=3, ten answerable questions)

| Strategy | Recall@3 | MRR@3 | Precision@3 | Median time |
|---|---:|---:|---:|---:|
| Semantic only | 100% | 1.000 | 36.67% | 19.10 ms |
| Lexical only | 100% | 1.000 | 36.67% | 9.31 ms |
| Hybrid RRF | 100% | 1.000 | 36.67% | 22.06 ms |
| Hybrid + cross-encoder | 100% | 1.000 | 36.67% | 93.37 ms |

All 12 repeated ranking lookups were Redis cache hits, with a 0.53 ms median warm lookup. This is not end-to-end latency or reranking latency; the cold top-3 search and warm candidate lookup have different limits, so no directly measured speedup ratio is claimed.

## Actual generation results

| Metric | Result |
|---|---:|
| Reference answer fact recall (10 answerable questions) | 100% |
| Reference-grounded gold-fact recall (10 answerable questions) | 100% |
| Citation coverage (answerable questions) | 100% |
| Valid citation/abstention format (all questions) | 100% |
| Correct abstentions | 2/2 |
| Citation guard rejections | 0 |
| Median generation time (12 questions) | 13.18 s |

The 25 automated tests passed, including real PostgreSQL/Redis integration, PDF extraction round-trip tests, and deterministic unit tests. The benchmark also verified the initial Streamlit application and server health.

## Interpretation

All four retrieval strategies tied on this intentionally small fixture corpus. These results show that the system and measurement pipeline work, not that hybrid retrieval wins or that it generalizes to production data. Reference-grounded gold-fact recall matches annotated phrases to cited evidence and is a proxy for groundedness, not proof of semantic entailment, absence of hallucination, or performance on unknown documents. More challenging, larger and diverse datasets with human-annotated claim-level judgments are necessary before making such claims.

## Reproduce

With local PostgreSQL/pgvector, Redis and Ollama configured as described in the [README](../README.md):

```bash
python -m evaluation.run --pdf-pipeline --fixture-dir sample-pdfs --require-cross-encoder --k 3 --output retrieval-report.json
python -m evaluation.run --pdf-pipeline --require-cross-encoder --generate --k 3 --output answer-report.json
```

Inspect the per-query ranked IDs, citations, generated answers, evidence and environment metadata rather than relying only on averages.
