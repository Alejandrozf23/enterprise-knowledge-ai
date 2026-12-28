import os
import pytest
from eka.evaluation.ann_benchmark import benchmark

@pytest.mark.skipif(not os.environ.get("EKA_ANN_TEST_DSN"),
                    reason="isolated ANN database not configured")
def test_ann_benchmark_real():
    import psycopg
    with psycopg.connect(os.environ["EKA_ANN_TEST_DSN"], autocommit=True) as conn:
        report = benchmark(conn, repetitions=1)
        assert report["dataset"]["distinct_vectors"] == 20000
        assert len(report["experiments"]) == 6
        for row in report["experiments"]:
            assert 0 <= row["recall_min"] <= row["recall_mean"] <= 1
            assert row["verified_index_queries"] == 30
            assert row["sample_count"] == 30
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM pg_indexes WHERE schemaname='pgvector_lab' AND indexname LIKE 'bench_%'")
            assert cur.fetchone()[0] == 0
