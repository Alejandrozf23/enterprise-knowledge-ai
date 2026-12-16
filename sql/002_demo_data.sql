BEGIN;

INSERT INTO documents (
    document_id, title, content
)
VALUES
    (
        'demo-s3',
        'Amazon S3',
        'Amazon S3 provides durable object storage.'
    ),
    (
        'demo-lambda',
        'AWS Lambda',
        'AWS Lambda executes functions in response to events.'
    ),
    (
        'demo-iam',
        'AWS IAM',
        'IAM manages users, roles and access permissions.'
    )
    ON CONFLICT (document_id) DO NOTHING;

INSERT INTO chunks (
    chunk_id,
    document_id,
    chunk_index,
    content,
    word_count
)
VALUES
    (
        'demo-s3-0',
        'demo-s3',
        0,
        'Amazon S3 provides durable object storage.',
        7
    ),
    (
        'demo-lambda-0',
        'demo-lambda',
        0,
        'AWS Lambda executes functions in response to events.',
        9
    ),
    (
        'demo-iam-0',
        'demo-iam',
        0,
        'IAM manages users, roles and access permissions.',
        8
    )
    ON CONFLICT (chunk_id) DO NOTHING;

INSERT INTO embedding_models (
    model_id,
    provider,
    dimensions,
    normalized
)
VALUES
    ('demo-minilm', 'local', 384, TRUE),
    ('demo-titan', 'bedrock', 512, TRUE)
    ON CONFLICT (model_id) DO NOTHING;

COMMIT;