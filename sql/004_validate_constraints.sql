BEGIN;

DO $$
BEGIN
    -- Foreign key validation
BEGIN
INSERT INTO chunks (
    chunk_id,
    document_id,
    chunk_index,
    content,
    word_count
)
VALUES (
           'validation-orphan',
           'validation-missing-document',
           0,
           'Test content',
           2
       );

RAISE EXCEPTION
            'Foreign key validation failed';

EXCEPTION
        WHEN foreign_key_violation THEN
            RAISE NOTICE
                'PASS: foreign key constraint';
END;

    -- Primary key validation
BEGIN
INSERT INTO documents (
    document_id,
    title,
    content
)
VALUES (
           'validation-duplicate',
           'Validation document',
           'Test content'
       );

INSERT INTO documents (
    document_id,
    title,
    content
)
VALUES (
           'validation-duplicate',
           'Duplicate document',
           'Test content'
       );

RAISE EXCEPTION
            'Primary key validation failed';

EXCEPTION
        WHEN unique_violation THEN
            RAISE NOTICE
                'PASS: primary key constraint';
END;

    -- Check constraint validation
BEGIN
INSERT INTO embedding_models (
    model_id,
    provider,
    dimensions,
    normalized
)
VALUES (
           'validation-invalid-model',
           'test',
           -1,
           TRUE
       );

RAISE EXCEPTION
            'Check constraint validation failed';

EXCEPTION
        WHEN check_violation THEN
            RAISE NOTICE
                'PASS: dimensions check constraint';
END;
END;
$$;

ROLLBACK;