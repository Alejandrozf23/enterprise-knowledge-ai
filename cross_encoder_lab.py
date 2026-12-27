import argparse
import math
import re
from time import perf_counter

import torch
from sentence_transformers import CrossEncoder


MODEL_NAME = "BAAI/bge-reranker-v2-m3"

CASES = [
    (
        "HTTP 412",
        {
            "D09": (
                "HTTP 403 indicates forbidden access."
            ),
            "D17": (
                "HTTP 412 indicates a failed precondition."
            ),
            "D13": (
                "CloudWatch collects logs and metrics."
            ),
        },
        "D17",
    ),
    (
        "Which permission allows uploading files to S3?",
        {
            "D11": (
                "The s3:GetObject permission allows "
                "reading objects."
            ),
            "D04": (
                "Lambda requires s3:PutObject permission "
                "to write objects to S3."
            ),
            "D13": (
                "CloudWatch collects logs and metrics."
            ),
        },
        "D04",
    ),
    (
        "Como controlar los gastos de AWS",
        {
            "D03": (
                "AWS Lambda executes code in response "
                "to events."
            ),
            "D14": (
                "AWS Budgets helps monitor cloud spending "
                "and configure cost alerts."
            ),
            "D13": (
                "CloudWatch collects logs and metrics."
            ),
        },
        "D14",
    ),
    (
        "Como almacenar archivos en la nube",
        {
            "D13": (
                "CloudWatch collects logs and metrics."
            ),
            "D01": (
                "Amazon S3 stores objects in buckets."
            ),
            "D14": (
                "AWS Budgets helps monitor cloud spending."
            ),
        },
        "D01",
    ),
]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--revision",
        required=True,
    )

    args = parser.parse_args()

    if not re.fullmatch(
        r"[0-9a-f]{40}",
        args.revision,
    ):
        parser.error("A complete model commit SHA is required")

    start = perf_counter()

    model = CrossEncoder(
        MODEL_NAME,
        revision=args.revision,
        device="cpu",
        max_length=512,
        trust_remote_code=False,
        activation_fn=torch.nn.Identity(),
    )

    loading_ms = (
        perf_counter() - start
    ) * 1000

    print("MODEL:", MODEL_NAME)
    print("REVISION:", args.revision)
    print("LOADING_MS:", round(loading_ms, 3))

    correct = 0
    reciprocal_ranks = []
    latencies = []

    for query, documents, expected in CASES:
        ids = list(documents)

        pairs = [
            (query, documents[chunk_id])
            for chunk_id in ids
        ]

        start = perf_counter()

        scores = model.predict(
            pairs,
            batch_size=4,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        duration_ms = (
            perf_counter() - start
        ) * 1000

        latencies.append(duration_ms)

        if scores.shape != (len(ids),):
            raise ValueError(
                f"Unexpected score shape: {scores.shape}"
            )

        ranked = []

        for original_rank, (chunk_id, score) in enumerate(
            zip(ids, scores, strict=True),
            start=1,
        ):
            score = float(score)

            if not math.isfinite(score):
                raise ValueError("Non-finite model score")

            ranked.append(
                (chunk_id, score, original_rank)
            )

        ranked.sort(
            key=lambda hit: (-hit[1], hit[2], hit[0])
        )

        print("\nQUERY:", query)

        for rank, hit in enumerate(ranked, start=1):
            print(
                rank,
                hit[0],
                f"{hit[1]:.6f}",
            )

        relevant_rank = next(
            rank
            for rank, hit in enumerate(ranked, start=1)
            if hit[0] == expected
        )

        correct += int(relevant_rank == 1)

        reciprocal_ranks.append(
            1.0 / relevant_rank
        )

        print("EXPECTED:", expected)
        print("RELEVANT_RANK:", relevant_rank)
        print("INFERENCE_MS:", round(duration_ms, 3))

    print("\nSUMMARY")
    print("Queries:", len(CASES))
    print("Hit@1:", correct / len(CASES))
    print(
        "MRR:",
        sum(reciprocal_ranks) / len(CASES),
    )
    print(
        "Mean inference ms:",
        sum(latencies) / len(latencies),
    )

    print("\nCROSS-ENCODER LAB COMPLETED")


if __name__ == "__main__":
    main()