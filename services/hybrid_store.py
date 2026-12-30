"""PostgreSQL FTS + pgvector retrieval with reciprocal rank fusion."""
import hashlib
import json
import math
from dataclasses import asdict
from typing import Iterable

from services.retrieval_types import SearchResult
from services.text_splitter import TextChunk


def reciprocal_rank_fusion(rankings: Iterable[Iterable[str]], k: int = 60):
    """Combine ranks, rather than incompatible raw cosine/FTS scores."""
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, chunk_id in enumerate(dict.fromkeys(ranking), 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + position)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def corpus_fingerprint(chunks: list[TextChunk], namespace: str, model: str) -> str:
    data = [namespace, model, [asdict(c) for c in sorted(chunks, key=lambda c: c.chunk_id)]]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def vector_literal(values) -> str:
    values = [float(v) for v in values]
    if len(values) != 384 or not all(math.isfinite(v) for v in values):
        raise ValueError("Expected a finite 384-dimensional embedding")
    if not any(values):
        raise ValueError("Cosine search requires a nonzero embedding")
    return "[" + ",".join(map(str, values)) + "]"


class RankingCache:
    """Optional best-effort Redis cache containing only ranked IDs and scores."""
    def __init__(self, client=None, ttl=300):
        if ttl <= 0:
            raise ValueError("Cache TTL must be positive")
        self.client = client
        self.ttl = ttl

    @staticmethod
    def key(corpus_id, query, limit, mode):
        digest = hashlib.sha256(
            json.dumps([corpus_id, query, limit, mode]).encode()
        ).hexdigest()
        return "documind:rank:v1:" + digest

    def get(self, key, valid_ids, limit):
        if self.client is None:
            return None
        try:
            raw = self.client.get(key)
            if raw is None:
                return None
            entries = json.loads(raw)
            if not isinstance(entries, list) or len(entries) > limit:
                return None
            seen = set()
            results = []
            for chunk_id, score in entries:
                score = float(score)
                if chunk_id not in valid_ids or chunk_id in seen or not math.isfinite(score):
                    return None
                seen.add(chunk_id)
                results.append((chunk_id, score))
            return results
        except Exception:
            return None

    def set(self, key, entries):
        if self.client is not None:
            try:
                self.client.setex(key, self.ttl, json.dumps(entries))
            except Exception:
                pass


class PostgresHybridStore:
    """Single-session immutable corpus; exact cosine + indexed FTS + RRF."""
    def __init__(self, database_url, namespace, redis_url="", embedder=None,
                 cache=None, model_name="all-MiniLM-L6-v2"):
        if not database_url or not namespace:
            raise ValueError("DATABASE_URL and corpus namespace are required")
        self.database_url = database_url
        self.namespace = namespace
        self.model_name = model_name
        if embedder is None:
            from sentence_transformers import SentenceTransformer
            embedder = SentenceTransformer(model_name)
        self.model = embedder
        if cache is None:
            client = None
            if redis_url:
                import redis
                client = redis.Redis.from_url(redis_url, socket_timeout=1,
                                              socket_connect_timeout=1)
            cache = RankingCache(client)
        self.cache = cache
        self.corpus_id = None
        self.chunks = {}
        self.last_cache_hit = False

    def _connect(self):
        import psycopg
        return psycopg.connect(self.database_url, connect_timeout=5)

    def _encode(self, texts):
        return self.model.encode(texts, normalize_embeddings=True,
                                 show_progress_bar=False)

    def build(self, chunks: list[TextChunk]):
        if not chunks or len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("A nonempty corpus with unique chunk IDs is required")
        corpus_id = corpus_fingerprint(chunks, self.namespace, self.model_name)
        # The fingerprint includes all text, source metadata and model identity.
        # An identical corpus is immutable; a changed upload gets another ID.
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT count(*) FROM documind_chunks WHERE corpus_id = %s",
                (corpus_id,),
            ).fetchone()[0]
            if existing != len(chunks):
                embeddings = list(self._encode(
                    [f"Document: {c.document_name}\n{c.text}" for c in chunks]))
                if len(embeddings) != len(chunks):
                    raise ValueError("Embedding count doesn't match corpus")
                rows = [(corpus_id, c.chunk_id, c.document_name, c.page_number,
                         c.text, vector_literal(v)) for c, v in zip(chunks, embeddings)]
                # Replace atomically; no partially indexed corpus is exposed.
                conn.execute("DELETE FROM documind_chunks WHERE corpus_id = %s",
                             (corpus_id,))
                with conn.cursor() as cursor:
                    cursor.executemany(
                        """INSERT INTO documind_chunks
                        (corpus_id, chunk_id, document_name, page_number, content, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s::vector)
                        ON CONFLICT (corpus_id, chunk_id) DO NOTHING""", rows)
        self.corpus_id = corpus_id
        self.chunks = {c.chunk_id: c for c in chunks}

    def search(self, query, top_k=6, mode="hybrid"):
        self.last_cache_hit = False
        query = query.strip()
        if not query or top_k <= 0:
            return []
        if mode not in {"hybrid", "semantic", "lexical"}:
            raise ValueError("Unknown retrieval mode")
        if self.corpus_id is None:
            raise ValueError("Build the corpus first")
        key = self.cache.key(self.corpus_id, query, top_k, mode)
        cached = self.cache.get(key, self.chunks, top_k)
        if cached is not None:
            self.last_cache_hit = True
            return [SearchResult(self.chunks[c], s) for c, s in cached]

        candidate_limit = max(30, top_k * 3)
        rankings = []
        with self._connect() as conn:
            if mode in {"hybrid", "semantic"}:
                embedding = vector_literal(self._encode([query])[0])
                rows = conn.execute(
                    """SELECT chunk_id, embedding <=> %s::vector AS distance
                    FROM documind_chunks WHERE corpus_id = %s
                    ORDER BY distance, chunk_id LIMIT %s""",
                    (embedding, self.corpus_id, candidate_limit),
                ).fetchall()
                rankings.append([row[0] for row in rows])
            if mode in {"hybrid", "lexical"}:
                rows = conn.execute(
                    """WITH terms AS (
                        SELECT COALESCE(
                            string_agg(quote_literal(term), ' | ')::tsquery, ''::tsquery
                        ) AS q
                        FROM unnest(tsvector_to_array(to_tsvector('english', %s))) AS term
                    )
                    SELECT chunk_id, ts_rank_cd(search_text, q) AS rank
                    FROM documind_chunks CROSS JOIN terms
                    WHERE corpus_id = %s AND search_text @@ q
                    ORDER BY rank DESC, chunk_id LIMIT %s""",
                    (query, self.corpus_id, candidate_limit),
                ).fetchall()
                rankings.append([row[0] for row in rows])
        ranked = reciprocal_rank_fusion(rankings)[:top_k]
        self.cache.set(key, ranked)
        return [SearchResult(self.chunks[c], s) for c, s in ranked]
