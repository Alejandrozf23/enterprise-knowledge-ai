import logging
import json
import os

from eka.infrastructure.aws.s3_ingestion import process_s3_event


logger = logging.getLogger("lambda_handler")
logger.setLevel(logging.INFO)


def lambda_handler(event, context):
    if isinstance(event, dict) and event.get("Event") == "s3:TestEvent":
        return {
            "processed_objects": 0,
            "results": [],
        }

    import boto3

    s3_client = boto3.client("s3")

    report = process_s3_event(
        event,
        s3_client,
        persist_results=os.environ.get("PERSIST_RESULTS", "false").lower() == "true",
        immutable_results=os.environ.get("IMMUTABLE_RESULTS", "false").lower() == "true",
    )

    logger.info(
        "Successfully processed %s S3 objects",
        report["processed_objects"],
    )

    stats = {
        "total": 0,
        "unique": 0,
        "duplicates": 0,
    }

    for result in report["results"]:
        for key in stats:
            stats[key] += result["stats"][key]

    logger.info(
        "ingestion_summary %s",
        json.dumps(
            {
                "event": "ingestion_completed",
                "processed_objects": report["processed_objects"],
                "documents": stats,
            },
            sort_keys=True,
        ),
    )

    if any("persistence_status" in item for item in report["results"]):
        counts = {"written": 0, "already_exists": 0}
        for item in report["results"]:
            counts[item["persistence_status"]] += 1
        logger.info("persistence_summary %s", json.dumps(counts, sort_keys=True))

    return report
