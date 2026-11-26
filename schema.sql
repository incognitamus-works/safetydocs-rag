CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id         SERIAL PRIMARY KEY,
    doc        TEXT NOT NULL,          -- document title, e.g. 'FDA General Principles of Software Validation'
    section    TEXT NOT NULL,          -- section heading the chunk belongs to
    page       INT  NOT NULL,          -- page where the chunk starts
    text       TEXT NOT NULL,
    embedding  vector(768) NOT NULL,   -- nomic-embed-text produces 768 numbers
    -- Full-text search column for Thursday's hybrid search.
    -- GENERATED ... STORED: Postgres computes and keeps it up to date automatically.
    tsv        tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);

-- Approximate nearest-neighbour index for fast vector search (cosine distance).
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

-- Inverted index for fast keyword search.
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
