CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documind_chunks (
    corpus_id text NOT NULL,
    chunk_id text NOT NULL,
    document_name text NOT NULL,
    page_number integer NOT NULL CHECK (page_number >= 1),
    content text NOT NULL,
    embedding vector(384) NOT NULL,
    search_text tsvector GENERATED ALWAYS AS (
        to_tsvector('english', document_name || ' ' || content)
    ) STORED,
    PRIMARY KEY (corpus_id, chunk_id)
);
CREATE INDEX IF NOT EXISTS documind_chunks_search_idx
    ON documind_chunks USING gin (search_text);
-- Exact cosine retrieval intentionally scoped to the active corpus.
-- A global HNSW index with post-filtering can under-return for small corpora.
