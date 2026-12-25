from psycopg import sql

from lexical_ranking import RankedSearchHit


class PostgresLexicalRepository:

    def __init__(
        self,
        connection,
        *,
        schema: str = "public",
        table: str = "chunks",
    ):
        self._connection = connection
        self._relation = sql.Identifier(schema, table)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        ranking: str = "rank",
    ) -> list[RankedSearchHit]:

        if not isinstance(query, str):
            raise TypeError("query must be a string")

        if type(top_k) is not int:
            raise TypeError("top_k must be an integer")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if ranking not in ("rank", "rank_cd"):
            raise ValueError("unsupported ranking")

        if not query.strip():
            return []

        rank_function = (
            sql.SQL("pg_catalog.ts_rank")
            if ranking == "rank"
            else sql.SQL("pg_catalog.ts_rank_cd")
        )

        statement = sql.SQL("""
            WITH search_query AS (
                SELECT websearch_to_tsquery(
                    'english',
                    %s
                ) AS value
            )
            SELECT
                c.chunk_id,
                c.content,
                {rank_function}(
                    c.search_vector,
                    q.value
                ) AS score
            FROM {relation} AS c
            CROSS JOIN search_query AS q
            WHERE
                numnode(q.value) > 0
                AND querytree(q.value) <> 'T'
                AND c.search_vector @@ q.value
            ORDER BY score DESC, c.chunk_id ASC
            LIMIT %s
        """).format(
            relation=self._relation,
            rank_function=rank_function,
        )

        with self._connection.cursor() as cursor:
            cursor.execute(
                statement,
                (query, top_k),
            )

            return [
                RankedSearchHit(
                    document_id=row[0],
                    content=row[1],
                    score=float(row[2]),
                )
                for row in cursor.fetchall()
            ]