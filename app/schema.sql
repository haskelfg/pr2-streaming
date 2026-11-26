CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id text PRIMARY KEY,
    source_path text UNIQUE NOT NULL,
    title text NOT NULL,
    revision text NOT NULL,
    pipeline text NOT NULL,
    media_type text NOT NULL,
    payload bytea NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal integer NOT NULL,
    page integer,
    locator text NOT NULL,
    title text NOT NULL,
    body text NOT NULL,
    embedding vector(384) NOT NULL,
    terms tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('russian', title || ' ' || locator), 'A') ||
        setweight(to_tsvector('russian', body), 'B')
    ) STORED,
    UNIQUE (document_id, ordinal)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_terms_gin ON chunks USING gin (terms);
