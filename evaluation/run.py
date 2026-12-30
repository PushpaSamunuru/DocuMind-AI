"""Run with: python -m evaluation.run [--generate] [--output report.json]."""
import argparse
import json
import importlib.metadata
import platform
import os
import statistics
import time
import uuid
from pathlib import Path

import config
from evaluation.pdf_fixture import build_pdf_corpus
from evaluation.metrics import answer_metrics, retrieval_metrics
from services.hybrid_store import PostgresHybridStore
from services.rag_engine import RAGEngine
from services.text_splitter import TextChunk


def mean_metrics(rows):
    return {key: round(statistics.mean(row[key] for row in rows if key in row), 4)
            for key in sorted({key for row in rows for key in row})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="Run local Ollama answer evaluation")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--pdf-pipeline", action="store_true",
                        help="Generate fixtures and ingest via the real PDF parser")
    parser.add_argument("--fixture-dir", type=Path, help="Save synthetic PDF fixtures")
    parser.add_argument("--require-cross-encoder", action="store_true",
                        help="Fail instead of silently measuring lexical fallback")
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("--k must be positive")
    dataset = json.loads(Path(__file__).with_name("dataset.json").read_text())
    ingest_started = time.perf_counter()
    chunks = (build_pdf_corpus(dataset["chunks"], args.fixture_dir)
              if args.pdf_pipeline or args.fixture_dir else
              [TextChunk(**row) for row in dataset["chunks"]])
    ingest_ms = (time.perf_counter() - ingest_started) * 1000
    store = PostgresHybridStore(config.DATABASE_URL, "eval-" + uuid.uuid4().hex, config.REDIS_URL)
    indexing_started = time.perf_counter()
    store.build(chunks)
    indexing_ms = (time.perf_counter() - indexing_started) * 1000
    engine = RAGEngine(model_name=config.OLLAMA_MODEL, host=config.OLLAMA_HOST,
                       reranker_model=config.RERANKER_MODEL, client=None if args.generate else object())
    report = {"dataset": dataset["description"], "k": args.k, "queries": len(dataset["questions"]),
              "embedding_model": config.EMBEDDING_MODEL, "reranker": config.RERANKER_MODEL,
              "generation_model": config.OLLAMA_MODEL if args.generate else None, "rows": []}
    report["input_pipeline"] = "synthetic PDFs" if args.pdf_pipeline or args.fixture_dir else "direct annotated chunks"
    report["corpus"] = {"documents": len({c.document_name for c in chunks}),
                        "pages": len({(c.document_name, c.page_number) for c in chunks}),
                        "chunks": len(chunks)}
    report["environment"] = {"python": platform.python_version(), "os": platform.platform(),
                             "cpu_count": os.cpu_count(), "github_sha": os.getenv("GITHUB_SHA"),
                             "package_versions": {name: importlib.metadata.version(name)
                                                  for name in ("sentence-transformers", "torch", "psycopg", "redis", "PyMuPDF")}}
    report["pdf_ingestion_ms"] = round(ingest_ms, 2)
    report["indexing_ms"] = round(indexing_ms, 2)
    try:
        # Warm the encoder/reranker on a query not counted in the benchmark.
        warmup_results = store.search("warmup probe", top_k=1)
        engine.rerank_results("warmup probe", warmup_results, top_n=1)
        if args.require_cross_encoder and engine.last_reranker != "cross-encoder":
            raise RuntimeError("Cross-encoder unavailable; refusing to label fallback as semantic reranking")
        for case in dataset["questions"]:
            row = {"id": case["id"], "question": case["question"], "retrieval": {}}
            for mode in ("semantic", "lexical", "hybrid"):
                started = time.perf_counter()
                results = store.search(case["question"], top_k=args.k, mode=mode)
                elapsed = (time.perf_counter() - started) * 1000
                metrics = retrieval_metrics([r.chunk.chunk_id for r in results], case["relevant"], args.k)
                row["retrieval"][mode] = {"metrics": metrics, "latency_ms": round(elapsed, 2),
                                          "ranked_ids": [r.chunk.chunk_id for r in results]}
            started = time.perf_counter()
            candidates = store.search(case["question"], top_k=max(24, args.k))
            ranked = engine.rerank_results(case["question"], candidates, top_n=args.k)
            if args.require_cross_encoder and engine.last_reranker != "cross-encoder":
                raise RuntimeError("Cross-encoder prediction failed during benchmark")
            row["retrieval"]["hybrid_rerank"] = {
                "metrics": retrieval_metrics([r.chunk.chunk_id for r in ranked], case["relevant"], args.k),
                "latency_ms": round((time.perf_counter()-started)*1000, 2),
                "reranker_used": engine.last_reranker,
                "ranked_ids": [r.chunk.chunk_id for r in ranked]}
            started = time.perf_counter()
            store.search(case["question"], top_k=max(24, args.k))
            row["warm_cache"] = {"hit": store.last_cache_hit,
                                 "latency_ms": round((time.perf_counter()-started)*1000, 2)}
            if args.generate:
                supplied = engine.context_results(ranked)
                generation_started = time.perf_counter()
                answer = "".join(engine.stream_answer(case["question"], supplied))
                row["generation_latency_ms"] = round((time.perf_counter() - generation_started) * 1000, 2)
                row["answer"] = answer
                row["generation"] = answer_metrics(answer, supplied, case["facts"], bool(case["relevant"]))
                row["citation_guard_rejected"] = not engine.last_audit.valid
            report["rows"].append(row)
        report["retrieval_summary"] = {
            mode: mean_metrics([row["retrieval"][mode]["metrics"] for row in report["rows"]
                                if row["retrieval"][mode]["metrics"] is not None])
            for mode in ("semantic", "lexical", "hybrid", "hybrid_rerank")}
        report["latency_summary_ms"] = {
            mode: round(statistics.median(row["retrieval"][mode]["latency_ms"] for row in report["rows"]), 2)
            for mode in ("semantic", "lexical", "hybrid", "hybrid_rerank")}
        report["warm_cache_hits"] = sum(row["warm_cache"]["hit"] for row in report["rows"])
        report["answer_summary"] = mean_metrics([row["generation"] for row in report["rows"]
                                                   if "generation" in row])
        report["warm_cache_median_ms"] = round(statistics.median(
            row["warm_cache"]["latency_ms"] for row in report["rows"]), 2)
        report["citation_guard_rejections"] = sum(row.get("citation_guard_rejected", False)
                                                  for row in report["rows"])
        if args.generate:
            report["generation_median_ms"] = round(statistics.median(
                row["generation_latency_ms"] for row in report["rows"]), 2)
        rendered = json.dumps(report, indent=2)
        if args.output:
            args.output.write_text(rendered + "\n")
        print(rendered)
    finally:
        # Evaluation uses a unique synthetic corpus; remove it after the run.
        with store._connect() as conn:
            conn.execute("DELETE FROM documind_chunks WHERE corpus_id = %s", (store.corpus_id,))


if __name__ == "__main__":
    main()
