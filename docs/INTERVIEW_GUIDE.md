# DocuMind AI — engineering interview guide

Use these as study prompts. Explain the system in your own words, inspect its source and run the experiments yourself; do not claim work you did not personally perform or metrics you cannot explain.

## 45-second overview

DocuMind AI is a local-first document intelligence platform built around retrieval-augmented generation. It reads text-based PDFs using PyMuPDF, creates overlapping chunks with document and page metadata, and indexes them in PostgreSQL using pgvector embeddings and full-text search. It combines lexical and semantic rankings with reciprocal rank fusion, reranks the evidence with a local MiniLM cross-encoder, and uses Ollama Gemma 3 to generate source-cited answers. Redis caches corpus-scoped retrieval rankings. A citation guard checks references before returning an answer. A reproducible evaluation suite measures retrieval, evidence-linked expected facts, citations, abstention and latency. There is also a lightweight FAISS backend.

## Questions to prepare

| Interview question | What a strong explanation covers |
|---|---|
| Why use RAG instead of fine-tuning? | Documents can change or be private; retrieval supplies current external context without retraining. Generation can still be wrong and retrieval may miss important evidence. |
| What happens when a PDF is uploaded? | PyMuPDF extracts each page; text is split into overlapping chunks, keeping filename, page and chunk identifiers. MiniLM produces normalized 384-dimensional vectors; the database also stores full-text search material. |
| What is hybrid search? | Independent PostgreSQL full-text rankings and pgvector cosine rankings; lexical search is useful for exact terminology and semantic search can cover paraphrases. |
| How does RRF work? | For a candidate with rank r in each list, add 1/(60+r), using one-based rank and counting a candidate once per list. A candidate in both lists gains evidence without mixing incompatible cosine/FTS raw scores. |
| Why use a cross-encoder after vector search? | The embedding model efficiently encodes queries and chunks independently; the cross-encoder jointly scores each query/passage pair. It is slower, so use it on a candidate shortlist rather than the whole large corpus. The app labels lexical fallback explicitly. |
| Why pgvector rather than FAISS? | PostgreSQL combines stored text, vectors, metadata, full-text search, persistence and SQL scoping. FAISS is still supported as a lightweight in-memory mode. The advanced path uses exact corpus-filtered cosine; it does not claim an HNSW performance advantage. |
| What exactly is cached? | Redis caches ranked chunk IDs and scores for five minutes, keyed by corpus fingerprint, retrieval mode, query and candidate limit. It does not cache generated answers or raw document passages. A failed cache is treated as a miss. |
| How do you avoid stale or cross-session retrieval? | The database corpus ID fingerprints session namespace, chunk text/metadata and embedding model. Scope database queries and cache keys to that corpus. Changed content produces a different fingerprint. This is local session isolation, not hardened multitenancy. |
| How does the citation guard work? | Prompt the model with actual document/page references, buffer output, check all citation labels against supplied context and approximate sentence coverage; withhold unreferenced or invalid output. This checks identity/coverage, not semantic entailment; correct-looking citations can still support the wrong claim. |
| How do you handle absent information? | Instruct the generator to use only supplied evidence and abstain when it cannot answer; the guard withholds answers with invalid citations. Test separately with known unanswerable queries. Neither mechanism guarantees all hallucinations are prevented. |
| How do Recall@k, MRR@k and Precision@k differ? | Recall measures the fraction of gold relevant chunks appearing within k results; reciprocal rank is 1/rank of the first relevant result, averaged over answerable questions; precision measures relevant results divided by k. Unanswerable queries have no gold relevant chunks and are evaluated separately. |
| What does groundedness mean here? | Reference-grounded gold-fact recall checks that an expected phrase is present in an answer unit citing the annotated actual evidence. It can miss paraphrases or fail to flag other unsupported claims. Claim-level human/entailment evaluation is the next step. |
| How did you test the system? | Separate deterministic unit tests (fusion, identifiers, guards, evaluation), real pgvector/Redis integration tests, synthetic PDF round trips, real-model evaluation with model identities recorded, and Streamlit smoke tests. See the benchmark report and individual results. |
| What did the results actually show? | On 6 synthetic PDFs / 12 questions, all 4 retrieval strategies tied at 100% Recall@3 and MRR 1.0. Warm ranking lookup median was 0.53 ms (not end-to-end). Gemma matched all annotated facts and correctly abstained twice. This is a smoke-quality benchmark, not general accuracy or a hybrid uplift claim. |
| How would you scale it or harden it? | Benchmark representative corpora; use scoped ANN indexes when warranted, batch embeddings, manage retention/deletion, introduce authentication and tenant authorization, add observability and claim-level verification, and evaluate citation quality and latency at larger k/corpus sizes. |

## Code navigation

- `services/pdf_processor.py`, `services/text_splitter.py` — ingestion, text and page metadata.
- `services/hybrid_store.py` — query vectors, pgvector/FTS, RRF, corpus scoping and Redis ranking cache.
- `db/schema.sql` — pgvector schema and PostgreSQL full-text index.
- `services/rag_engine.py` — reranking, context, Ollama generation and output guard integration.
- `services/citations.py` — citation identity and approximate sentence coverage.
- `evaluation/metrics.py`, `evaluation/run.py` — reference metrics and actual inference benchmark.
- `app.py` — Streamlit user workflow, evidence panel and PDF highlighting.
- `tests/` and `.github/workflows/` — automated verification.

## Independent coding exercises

1. Change RRF k from 60 to 30 in a test; compute the fused ranks by hand for two three-item lists, then compare with the implementation.
2. Add a small synthetic fact, a paraphrased question and gold relevant chunk; rerun the evaluator and explain any ranking change.
3. Demonstrate invalid and missing-page citations being rejected by the guard. Add a unit test for a correctly formatted citation containing an unsupported claim and explain why it still requires semantic verification.
4. Disable Redis and confirm search still works with a cache miss. Alter document text and show that a changed corpus fingerprint does not reuse stale cached rankings.
5. Compare lexical-only, semantic-only, and hybrid results on a more challenging set. Do not report a performance improvement unless the measured results support it.

## Résumé-ready statement (after reviewing the implementation)

Engineered a local-first PDF RAG system with PostgreSQL/pgvector hybrid search (full-text + embeddings, RRF), MiniLM cross-encoder reranking, Redis caching, and page-level citation guards; verified 25 automated tests and a synthetic 12-question benchmark with 100% Recall@3 and 2/2 correct abstentions.

Qualify the small synthetic dataset whenever citing these scores.
