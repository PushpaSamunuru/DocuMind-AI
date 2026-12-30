# DocuMind AI — Advanced RAG Engineering

**Verified benchmark:** 25/25 automated tests passed; 100% Recall@3 on 10 answerable questions and 2/2 correct abstentions in a 12-question synthetic evaluation. All four retrieval strategies tied on this corpus, not a production-accuracy claim.

- [Measured benchmark and reproducible reports](docs/BENCHMARK.md)
- [Two-minute demonstration walkthrough](docs/DEMO.md)
- [Engineering interview guide](docs/INTERVIEW_GUIDE.md)


A local-first document intelligence application for text-based PDFs. Upload multiple documents, ask questions through a Streamlit chat, inspect the exact document page behind a cited answer, and compare retrieval strategies with a reproducible evaluation dataset.

## Architecture

```mermaid
flowchart LR
    A[PDF uploads] --> B[PyMuPDF page extraction]
    B --> C[Overlapping chunks + page metadata]
    C --> D[MiniLM embeddings]
    D --> E[(PostgreSQL + pgvector)]
    C --> E
    Q[User question] --> R{Redis ranking cache}
    R -->|Miss| F[Vector cosine search]
    R -->|Miss| G[Full-text search]
    E --> F
    E --> G
    F --> H[Reciprocal rank fusion]
    G --> H
    H --> R
    H --> I[Cross-encoder reranking]
    R -->|Hit| I
    I --> J[Context + page citations]
    J --> K[Local Gemma 3 / Ollama]
    K --> L[Citation identity and coverage guard]
    L --> M[Answer + clickable evidence / abstention]
```

### What is implemented

- **Hybrid retrieval:** independent PostgreSQL full-text and pgvector cosine rankings, combined using reciprocal rank fusion (RRF, k=60). Full-text uses English stemming and OR-combined query lexemes, with a GIN index.
- **Vector persistence:** 384-dimensional MiniLM embeddings stored alongside chunk IDs, source filenames and page numbers. Exact cosine search is scoped to one corpus. FAISS remains available as the existing lightweight alternative.
- **Semantic reranking:** a MiniLM cross-encoder scores query/passage pairs, with visibly labeled lexical fallback if the model fails to load or predict.
- **Redis:** five-minute retrieval ranking cache, scoped by corpus fingerprint and retrieval parameters. Stores chunk IDs and scores, not document passages or raw query text. Malformed or unavailable cache is treated as a miss.
- **Citations:** answers are buffered and checked for allowed filename/page references and approximate sentence/bullet coverage before display. Invalid or missing references trigger abstention. Only cited pages appear in the evidence panel.
- **Evaluation:** 12 synthetic queries (10 answerable, 2 unanswerable), 12 chunks, gold relevance IDs and annotated evidence facts. Recall@k, MRR@k, precision@k, hit rate, latency, cache hits, reference fact recall, grounded gold-fact recall, citation coverage and correct abstention.
- **Automated tests:** deterministic unit tests plus real PostgreSQL/Redis integration tests in GitHub Actions.

## Quick start — advanced backend

Requirements: Python 3.11/3.12, Docker with Compose, and a running local Ollama installation.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull gemma3:4b
docker compose up -d --wait
export DOCUMIND_BACKEND=postgres
export DATABASE_URL=postgresql://documind:documind-local@localhost:5432/documind
export REDIS_URL=redis://localhost:6379/0
streamlit run app.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` and set the environment variables using `$env:DOCUMIND_BACKEND = "postgres"` (repeat for DATABASE_URL and REDIS_URL). The first use downloads the embedding and reranking models; Ollama must already be serving the selected generation model.

The Compose database automatically initializes `db/schema.sql` when its volume is first created. If reusing an existing database, apply the schema manually:

```bash
docker compose exec -T postgres psql -U documind -d documind < db/schema.sql
```

The example password and exposed localhost ports are for local development only. Set POSTGRES_PASSWORD and a matching DATABASE_URL if you change them. To customize Ollama, set OLLAMA_HOST and OLLAMA_MODEL.

### Lightweight existing workflow

Without Docker, leave DOCUMIND_BACKEND unset (FAISS default), start your local Ollama server, then run:

```bash
streamlit run app.py
```

The legacy FAISS retrieval retains its existing semantic + keyword heuristic. Redis and PostgreSQL are only used in postgres mode.

## Evaluation

With the advanced stack running and DATABASE_URL configured:

```bash
python -m evaluation.run --k 3 --output retrieval-report.json
python -m evaluation.run --k 3 --generate --output answer-report.json
```

For a complete synthetic PDF-to-answer evaluation, use:

```bash
python -m evaluation.run --pdf-pipeline --fixture-dir sample-pdfs --require-cross-encoder --generate --k 3 --output answer-report.json
```

This creates six two-page example documents, verifies their PyMuPDF extraction and chunking against gold annotations, indexes the extracted chunks, uses the real embedding/reranking models, and runs Ollama. The separate **Real-model RAG benchmark** GitHub Actions workflow (branch push or manual dispatch) publishes JSON reports, the demo PDFs, runtime metadata and the Ollama model digest as an artifact. It refuses to report lexical fallback as cross-encoder results. The workflow verifies that the initial Streamlit app renders and its server is healthy; it does not automate browser file upload or clicks.

The evaluator compares semantic-only, lexical-only, hybrid RRF and hybrid + reranking. It records which reranker actually ran, per-query retrieval metrics, median latency, and warm-cache results. The optional generation run measures answerability, citation identity, and whether expected fact phrases occur in a sentence citing the annotated evidence. It also records citation guard rejection.

The small synthetic dataset demonstrates evaluation mechanics, **not production quality or a measured improvement claim**. Gold-fact matching is a conservative reference-based proxy, not a general semantic-entailment judge: paraphrases can be missed, wrong relationships or extra claims can pass, and human review is still necessary. Latency varies with model warmup, host and corpus size. The test doubles do not measure real model quality.

## Tests

```bash
python -m unittest discover -s tests -v
# With the local Docker services running:
export TEST_DATABASE_URL=postgresql://documind:documind-local@localhost:5432/documind
export TEST_REDIS_URL=redis://localhost:6379/0
python -m unittest discover -s tests -v
```

Core tests cover RRF, scope isolation, cache expiry configuration and failure handling, citation validation, fallback reranking, corpus fingerprinting and evaluation calculations. The integration tests require real pgvector and Redis; CI provisions them and uses deterministic test embeddings, avoiding model downloads.

## Local privacy and limitations

- This is a single-user local portfolio application, not a hardened multitenant service. Postgres mode persists extracted text and vectors by session/corpus; clearing chat does not delete the persisted corpus. Cached rankings expire automatically. For disposable demo data, `docker compose down -v` permanently removes the local database volume.
- Exact cosine search is intentionally corpus-filtered. For large datasets, evaluate partitioned/filtered ANN indexes before claiming scalability.
- PDF ingestion supports text-based PDFs; scanned/image-only files require OCR, which is outside this implementation.
- Valid citations are references to supplied pages, not proof of entailment. Do not use this system for high-stakes decisions without verification.
- Real-model values are recorded for the small synthetic corpus in [the verified benchmark](docs/BENCHMARK.md); do not generalize them to production datasets.

## Existing application UI (before the advanced backend update)

<img width="900" alt="DocuMind PDF conversation and viewer" src="https://github.com/user-attachments/assets/c06dcb2d-c1e3-42a8-9c70-1cd5dfb0d9c6" />
<img width="900" alt="DocuMind evidence and PDF page view" src="https://github.com/user-attachments/assets/6dcef884-5d96-42fa-b57a-c2fa86add906" />
<img width="900" alt="DocuMind application screenshot" src="https://github.com/user-attachments/assets/bb5af177-cacb-4e67-8f97-d26c7ead7ba1" />
