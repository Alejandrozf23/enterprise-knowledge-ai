from getpass import getpass

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from vector_math import cosine_similarity


password = getpass("PostgreSQL password: ")

with psycopg.connect(
    host="127.0.0.1",
    port=5433,
    dbname="eka",
    user="eka_app",
    password=password,
    connect_timeout=5,
) as connection:

    register_vector(connection)

    a = [1.0, 0.0, 0.0]
    b = [0.6, 0.8, 0.0]

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT
                vector_dims(%s),
                vector_norm(%s),
                1 - (%s <=> %s)
            """,
            (
                Vector(a),
                Vector(a),
                Vector(a),
                Vector(b),
            ),
        )

        dimensions, norm, sql_similarity = (
            cursor.fetchone()
        )

    python_similarity = cosine_similarity(a, b)

    print("Dimensions:", dimensions)
    print("L2 norm:", norm)
    print("SQL similarity:", sql_similarity)
    print("Python similarity:", python_similarity)

    assert dimensions == 3
    assert abs(norm - 1.0) < 1e-6
    assert abs(
        sql_similarity - python_similarity
    ) < 1e-6

    print("VECTOR VALIDATION PASSED")