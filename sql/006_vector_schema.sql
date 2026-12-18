BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;

ALTER TABLE public.embedding_models
    ADD CONSTRAINT embedding_models_id_dimensions_key
        UNIQUE (model_id, dimensions);

CREATE TABLE public.embeddings (
                                   chunk_id TEXT NOT NULL
                                       REFERENCES public.chunks(chunk_id)
                                           ON DELETE CASCADE,

                                   model_id TEXT NOT NULL,

                                   dimensions INTEGER NOT NULL
                                       CHECK (dimensions > 0),

                                   embedding VECTOR NOT NULL,

                                   created_at TIMESTAMPTZ NOT NULL
                                       DEFAULT CURRENT_TIMESTAMP,

                                   PRIMARY KEY (chunk_id, model_id),

                                   CONSTRAINT embeddings_model_dimensions_fk
                                       FOREIGN KEY (model_id, dimensions)
                                           REFERENCES public.embedding_models(
                                                                              model_id,
                                                                              dimensions
                                               ),

                                   CONSTRAINT embeddings_vector_dimensions_check
                                       CHECK (
                                           vector_dims(embedding) = dimensions
                                           ),

                                   CONSTRAINT embeddings_nonzero_vector_check
                                       CHECK (
                                           vector_norm(embedding) > 0
                                           )
);

GRANT SELECT, INSERT
    ON public.embeddings
    TO eka_app;

COMMIT;