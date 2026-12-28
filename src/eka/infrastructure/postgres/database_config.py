import os


def connect_database(*, password=None):
    import psycopg
    return psycopg.connect(
        host=os.getenv('EKA_DB_HOST', '127.0.0.1'),
        port=int(os.getenv('EKA_DB_PORT', '5433')),
        dbname=os.getenv('EKA_DB_NAME', 'eka'),
        user=os.getenv('EKA_DB_USER', 'eka_app'),
        password=password if password is not None else os.environ['EKA_DB_PASSWORD'],
        connect_timeout=5,
    )
