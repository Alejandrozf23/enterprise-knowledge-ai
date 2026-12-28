from pathlib import Path
from shutil import copy2, rmtree

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "build" / "lambda"

# Explicit allowlist: only the transitive ingestion runtime, not DB or ML.
PACKAGE_FILES = (
    "eka/__init__.py",
    "eka/documents/__init__.py",
    "eka/documents/document_batch_validator.py",
    "eka/documents/document_chunking.py",
    "eka/documents/document_collection_processor.py",
    "eka/documents/document_identity.py",
    "eka/documents/document_ingestion.py",
    "eka/documents/document_models.py",
    "eka/documents/document_normalizer.py",
    "eka/infrastructure/__init__.py",
    "eka/infrastructure/aws/__init__.py",
    "eka/infrastructure/aws/document_persistence.py",
    "eka/infrastructure/aws/lambda_handler.py",
    "eka/infrastructure/aws/s3_ingestion.py",
)


def main():
    sources = [(ROOT / "src" / name, TARGET / name) for name in PACKAGE_FILES]
    sources.append((ROOT / "requirements.txt", TARGET / "requirements.txt"))
    for source, _ in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
    if TARGET.exists():
        rmtree(TARGET)
    for source, destination in sources:
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy2(source, destination)
    print(f"Prepared {len(sources)} files in {TARGET}")


if __name__ == "__main__":
    main()
