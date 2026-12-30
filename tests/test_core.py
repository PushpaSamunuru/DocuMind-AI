import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from evaluation.metrics import answer_metrics, retrieval_metrics
from services.citations import ABSTENTION, audit_answer, citation_label
from services.hybrid_store import RankingCache, corpus_fingerprint, reciprocal_rank_fusion, vector_literal
from services.pdf_processor import DocumentPage
from services.rag_engine import RAGEngine
from services.retrieval_types import SearchResult
from services.text_splitter import TextChunk, create_document_chunks


def source(chunk_id="a", document="Policy.pdf", page=1, text="Vacation is 18 days."):
    return SearchResult(TextChunk(chunk_id, document, page, text), 0.2)


class FakeRedis:
    def __init__(self):
        self.data = {}
        self.last_ttl = None

    def get(self, key):
        return self.data.get(key)

    def setex(self, key, ttl, value):
        self.last_ttl = ttl
        self.data[key] = value


class FakeChat:
    def __init__(self, text):
        self.text = text

    def chat(self, **kwargs):
        self.messages = kwargs["messages"]
        return [SimpleNamespace(message=SimpleNamespace(content=self.text))]


class RetrievalTests(unittest.TestCase):
    def test_fusion_rewards_agreement(self):
        ranked = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]])
        self.assertEqual(ranked[0][0], "b")
        self.assertAlmostEqual(ranked[0][1], 1/62 + 1/61)

    def test_fusion_deduplicates_and_handles_empty(self):
        self.assertEqual(reciprocal_rank_fusion([[], ["a", "a"]]), [("a", 1/61)])
        self.assertEqual(reciprocal_rank_fusion([]), [])

    def test_fingerprint_order_and_scope(self):
        chunks = [source().chunk, source("b").chunk]
        fingerprint = corpus_fingerprint(chunks, "session1", "model")
        self.assertEqual(fingerprint, corpus_fingerprint(chunks[::-1], "session1", "model"))
        self.assertNotEqual(fingerprint, corpus_fingerprint(chunks, "session2", "model"))
        self.assertNotEqual(fingerprint, corpus_fingerprint(chunks, "session1", "other"))
        self.assertNotEqual(fingerprint, corpus_fingerprint([source(text="changed").chunk], "session1", "model"))

    def test_chunk_ids_distinguish_similar_filenames(self):
        chunks = create_document_chunks([DocumentPage("a b.pdf", 1, "hello"),
                                         DocumentPage("a_b.pdf", 1, "hello")])
        self.assertNotEqual(chunks[0].chunk_id, chunks[1].chunk_id)

    def test_vector_dimension_and_finiteness(self):
        self.assertTrue(vector_literal([1.0] * 384).startswith("[1.0,"))
        for invalid in ([0.0]*384, [float("nan")]*384, [1.0]):
            with self.assertRaises(ValueError):
                vector_literal(invalid)

    def test_cache_limits_and_scopes(self):
        redis = FakeRedis()
        cache = RankingCache(redis, ttl=30)
        key = cache.key("corpus-a", "private query", 3, "hybrid")
        self.assertNotIn("private query", key)
        self.assertNotEqual(key, cache.key("corpus-b", "private query", 3, "hybrid"))
        self.assertNotEqual(key, cache.key("corpus-a", "private query", 3, "lexical"))
        cache.set(key, [("a", 0.2)])
        self.assertEqual(cache.get(key, {"a"}, 3), [("a", 0.2)])
        self.assertEqual(redis.last_ttl, 30)
        self.assertIsNone(cache.get(key, {"b"}, 3))
        self.assertIsNone(cache.get(key, {"a"}, 0))

    def test_corrupt_cache_misses(self):
        redis = FakeRedis()
        cache = RankingCache(redis)
        redis.data["key"] = "not JSON"
        self.assertIsNone(cache.get("key", {"a"}, 5))
        redis.data["key"] = '[["a", NaN]]'
        self.assertIsNone(cache.get("key", {"a"}, 5))

    def test_redis_failure_is_nonfatal(self):
        class BrokenRedis:
            def get(self, key):
                raise ConnectionError("offline")
            def setex(self, *args):
                raise ConnectionError("offline")
        cache = RankingCache(BrokenRedis())
        self.assertIsNone(cache.get("x", {"a"}, 2))
        cache.set("x", [("a", 1)])


class CitationTests(unittest.TestCase):
    def test_valid_and_numbered_citations(self):
        label = citation_label(source())
        self.assertTrue(audit_answer(f"1. Vacation is 18 days. {label}", [label]).valid)

    def test_unknown_citation_and_uncited_claim(self):
        label = citation_label(source())
        self.assertFalse(audit_answer("Vacation is unlimited [Other.pdf, Page 2]", [label]).valid)
        self.assertFalse(audit_answer(f"Vacation is 18 days {label}. Bonuses are unlimited.", [label]).valid)
        self.assertFalse(audit_answer(f"Vacation is 18 days {label}. Fake claim CITATIONTOKEN.", [label]).valid)

    def test_abstention(self):
        self.assertTrue(audit_answer(ABSTENTION, []).abstained)

    def test_generation_rejects_unseen_page(self):
        client = FakeChat("Vacation is 18 days [Policy.pdf, Page 2].")
        engine = RAGEngine(client=client)
        self.assertEqual("".join(engine.stream_answer("Vacation?", [source()])), ABSTENTION)
        self.assertFalse(engine.last_audit.valid)

    def test_generation_allows_real_citation(self):
        answer = "Vacation is 18 days [Policy.pdf, Page 1]."
        engine = RAGEngine(client=FakeChat(answer))
        self.assertEqual("".join(engine.stream_answer("Vacation?", [source()])), answer)

    def test_excluded_context_not_authorized(self):
        first = source()
        second = source("b", "Other.pdf", 2)
        engine = RAGEngine(client=FakeChat("Vacation is 18 days [Other.pdf, Page 2]."), max_context_chars=200)
        self.assertEqual(engine.context_results([first, second]), [first])
        self.assertEqual("".join(engine.stream_answer("Vacation?", [first, second])), ABSTENTION)

    def test_cross_encoder_path_and_fallback_explicit(self):
        first, second = source(), source("b", text="Other material")
        engine = RAGEngine(client=object())
        engine._load_reranker = lambda: SimpleNamespace(predict=lambda *args, **kwargs: [0.1, 0.9])
        self.assertEqual(engine.rerank_results("vacation", [first, second], 1), [second])
        self.assertEqual(engine.last_reranker, "cross-encoder")
        engine._load_reranker = lambda: None
        self.assertEqual(engine.rerank_results("vacation", [first, second], 1), [first])
        self.assertEqual(engine.last_reranker, "lexical fallback")


class EvaluationTests(unittest.TestCase):
    def test_retrieval_metric(self):
        scores = retrieval_metrics(["x", "a", "b"], ["a", "b"], 2)
        self.assertEqual(scores, {"recall": 0.5, "mrr": 0.5, "precision": 0.5, "hit": 1.0})
        self.assertIsNone(retrieval_metrics(["a"], [], 1))

    def test_gold_fact_grounding(self):
        result = source()
        facts = [{"aliases":["18 days"],"evidence":{"a":"18 days"}}]
        grounded = answer_metrics("Vacation is 18 days [Policy.pdf, Page 1].", [result], facts)
        self.assertEqual(grounded["grounded_gold_fact_recall"], 1)
        wrong = answer_metrics("Vacation is 18 days [Fake.pdf, Page 9].", [result], facts)
        self.assertEqual(wrong["gold_fact_recall"], 1)
        self.assertEqual(wrong["grounded_gold_fact_recall"], 0)
        # An identical numeric fact on an unrelated cited page is not accepted.
        unrelated = source("b", "Other.pdf", 1)
        wrong = answer_metrics("Vacation is 18 days [Other.pdf, Page 1].", [result, unrelated], facts)
        self.assertEqual(wrong["grounded_gold_fact_recall"], 0)

    def test_fact_mentions_in_other_sentence_do_not_count_as_cited(self):
        result = source()
        facts = [{"aliases":["18 days"],"evidence":{"a":"18 days"}}]
        unrelated = source("b", "Other.pdf", 9)
        answer = "Vacation is 18 days [Other.pdf, Page 9]. Other detail [Policy.pdf, Page 1]."
        metrics = answer_metrics(answer, [result, unrelated], facts)
        self.assertEqual(metrics["citation_valid"], 1)
        self.assertEqual(metrics["grounded_gold_fact_recall"], 0)

    def test_dataset_integrity(self):
        dataset = json.loads((Path(__file__).parents[1] / "evaluation/dataset.json").read_text())
        chunks = {c["chunk_id"]: c["text"] for c in dataset["chunks"]}
        self.assertEqual(len(chunks), len(dataset["chunks"]))
        for case in dataset["questions"]:
            self.assertTrue(set(case["relevant"]) <= set(chunks))
            for fact in case["facts"]:
                for chunk_id, quote in fact["evidence"].items():
                    self.assertIn(chunk_id, case["relevant"])
                    self.assertIn(quote, chunks[chunk_id])

    def test_abstention_metric(self):
        self.assertEqual(answer_metrics(ABSTENTION, [], [], False)["correct_abstention"], 1)
        self.assertEqual(answer_metrics("Made up", [], [], False)["correct_abstention"], 0)


if __name__ == "__main__":
    unittest.main()
