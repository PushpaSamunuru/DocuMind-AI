"""Real PostgreSQL/Redis integration; skipped unless TEST_DATABASE_URL is set."""
import os
import unittest
import uuid
from pathlib import Path

from services.hybrid_store import PostgresHybridStore
from services.text_splitter import TextChunk


class FixtureEmbedder:
    def encode(self, texts, **kwargs):
        # Deterministic test double, not a benchmark of semantic quality.
        return [[1.0, 0.0] + [0.0]*382 if "vacation" in t.lower()
                else [0.0, 1.0] + [0.0]*382 for t in texts]


@unittest.skipUnless(os.getenv("TEST_DATABASE_URL"), "requires PostgreSQL with pgvector")
class PostgresTests(unittest.TestCase):
    def setUp(self):
        self.url = os.environ["TEST_DATABASE_URL"]
        self.redis = os.getenv("TEST_REDIS_URL", "")
        self.namespace = uuid.uuid4().hex
        self.stores = []
        import psycopg
        with psycopg.connect(self.url) as conn:
            conn.execute((Path(__file__).parents[1] / "db/schema.sql").read_text())

    def store(self, suffix, chunks):
        store = PostgresHybridStore(self.url, self.namespace + suffix, self.redis,
                                    embedder=FixtureEmbedder(), model_name="test-fixture")
        store.build(chunks)
        self.stores.append(store)
        return store

    def tearDown(self):
        for store in self.stores:
            with store._connect() as conn:
                conn.execute("DELETE FROM documind_chunks WHERE corpus_id=%s", (store.corpus_id,))

    def test_hybrid_modes_and_scope(self):
        store = self.store("a", [TextChunk("vac", "Leave.pdf", 1, "Vacation: 18 days"),
                                 TextChunk("security", "Security.pdf", 1, "Passwords: 14 characters")])
        self.store("b", [TextChunk("private", "Private.pdf", 1, "Vacation: 100 days")])
        for mode in ("semantic", "lexical", "hybrid"):
            results = store.search("How much vacation?", top_k=3, mode=mode)
            self.assertEqual(results[0].chunk.chunk_id, "vac")
            self.assertNotIn("private", [r.chunk.chunk_id for r in results])

    def test_cache_and_changed_corpus(self):
        store = self.store("same", [TextChunk("vac", "Leave.pdf", 1, "Vacation: 18 days")])
        store.search("vacation")
        self.assertFalse(store.last_cache_hit)
        store.search("vacation")
        if self.redis:
            self.assertTrue(store.last_cache_hit)
        updated = self.store("same", [TextChunk("vac", "Leave.pdf", 1, "Vacation: 20 days")])
        self.assertNotEqual(store.corpus_id, updated.corpus_id)
        results = updated.search("vacation")
        self.assertFalse(updated.last_cache_hit)
        self.assertIn("20 days", results[0].chunk.text)


if __name__ == "__main__":
    unittest.main()
