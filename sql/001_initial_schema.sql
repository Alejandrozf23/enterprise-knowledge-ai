BEGIN;

CREATE TABLE IF NOT EXISTS documents (
                                         document_id TEXT PRIMARY KEY,
                                         title TEXT NOT NULL,
                                         content TEXT NOT NULL,
                                         created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

                                         CHECK (length(btrim(title)) > 0),
    CHECK (length(btrim(content)) > 0)
    );

CREATE TABLE IF NOT EXISTS chunks (
                                      chunk_id TEXT PRIMARY KEY,

                                      document_id TEXT NOT NULL
                                      REFERENCES documents(document_id)
    ON DELETE CASCADE,

    chunk_index INTEGER NOT NULL
    CHECK (chunk_index >= 0),

    content TEXT NOT NULL
    CHECK (length(btrim(content)) > 0),

    word_count INTEGER NOT NULL
    CHECK (word_count > 0),

    UNIQUE (document_id, chunk_index)
    );

CREATE TABLE IF NOT EXISTS embedding_models (
                                                model_id TEXT PRIMARY KEY,

                                                provider TEXT NOT NULL,

                                                dimensions INTEGER NOT NULL
                                                CHECK (dimensions > 0),

    normalized BOOLEAN NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
    );

COMMIT;