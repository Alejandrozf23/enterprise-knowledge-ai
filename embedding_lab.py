from sentence_transformers import SentenceTransformer

from vector_math import cosine_similarity, l2_norm


MODEL_ID = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

model = SentenceTransformer(
    MODEL_ID,
    device="cpu",
    trust_remote_code=False,
)

query = "¿Cómo almacenar documentos en la nube?"

documents = [
    "Amazon S3 provides durable object storage.",
    "AWS Lambda executes functions in response to events.",
    "IAM manages users, roles and access permissions.",
    "Python supports object-oriented programming.",
    "Football is a popular international sport.",
]

texts = [query, *documents]

print("Model:", MODEL_ID)
print("Dimensions:", model.get_sentence_embedding_dimension())
print("Max sequence length:", model.max_seq_length)

print("\nTOKENIZATION")

for text in texts:
    tokens = model.tokenizer.tokenize(text)

    ids = model.tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
    )["input_ids"]

    print("\nText:", text)
    print("Tokens:", tokens)
    print("Token count:", len(ids))

print("\nGENERATING EMBEDDINGS")

vectors = model.encode(
    texts,
    batch_size=8,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=False,
).tolist()

print("Vectors:", len(vectors))
print("Dimensions:", len(vectors[0]))
print("First 5 values:", vectors[0][:5])
print("Query norm:", l2_norm(vectors[0]))

query_vector = vectors[0]

ranking = [
    (
        cosine_similarity(query_vector, vector),
        document,
    )
    for document, vector in zip(
        documents,
        vectors[1:],
        strict=True,
    )
]

ranking.sort(
    key=lambda item: item[0],
    reverse=True,
)

print("\nSEMANTIC RANKING")

for position, (score, document) in enumerate(
    ranking,
    start=1,
):
    print(f"{position}. {score:.6f} | {document}")