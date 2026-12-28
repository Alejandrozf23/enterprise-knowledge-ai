import argparse
import json
from getpass import getpass
from pathlib import Path
from eka.infrastructure.postgres.database_config import connect_database
from eka.persistence.document_persistence_service import persist_artifact
from eka.infrastructure.postgres.postgres_document_repository import PostgresDocumentRepository


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('artifact', type=Path)
    args = parser.parse_args()
    artifact = json.loads(args.artifact.read_text(encoding='utf-8'))
    password = getpass('eka_app password: ')
    persist_artifact(artifact, PostgresDocumentRepository(lambda: connect_database(password=password)))
    print('ARTIFACT PERSISTENCE PASSED')


if __name__ == '__main__':
    main()
