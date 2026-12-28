import statistics
from time import perf_counter

from eka.evaluation.ann_metrics import percentile, recall_at_k, speedup

QUERY = """
    SELECT id FROM pgvector_lab.vectors
    ORDER BY embedding <=> %s::vector LIMIT %s
"""
CONFIGS = {
    "hnsw": ("bench_hnsw", "hnsw.ef_search", (40, 100, 200),
             "USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=64)"),
    "ivfflat": ("bench_ivfflat", "ivfflat.probes", (1, 4, 10),
                "USING ivfflat (embedding vector_cosine_ops) WITH (lists=20)"),
}

def index_names(plan):
    names = []
    if "Index Name" in plan:
        names.append(plan["Index Name"])
    for child in plan.get("Plans", []):
        names.extend(index_names(child))
    return names

def summarize(samples):
    return {
        "sample_count": len(samples),
        "p50_ms": percentile(samples, 50),
        "p95_ms": percentile(samples, 95),
        "p99_ms": percentile(samples, 99),
        "mean_ms": statistics.mean(samples),
    }

def benchmark(connection, repetitions=3, k=10):
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    if type(k) is not int or not 1 <= k <= 40:
        raise ValueError("k must be an integer between 1 and 40")
    # Caller must provide a fresh, idle autocommit connection.
    if not connection.autocommit:
        raise ValueError("an autocommit connection is required")
    with connection.transaction(force_rollback=True):
        with connection.cursor() as cur:
            cur.execute("SET LOCAL statement_timeout = '300s'")
            cur.execute("SET LOCAL max_parallel_workers_per_gather = 0")
            cur.execute("SELECT version(), (SELECT extversion FROM pg_extension WHERE extname='vector')")
            version, extension = cur.fetchone()
            cur.execute("""
                SELECT count(*), count(DISTINCT embedding::text),
                       min(vector_dims(embedding)), max(vector_dims(embedding)),
                       pg_total_relation_size('pgvector_lab.vectors')
                FROM pgvector_lab.vectors
            """)
            n, distinct, lo, hi, size = cur.fetchone()
            cur.execute("SELECT id, embedding::text FROM pgvector_lab.queries ORDER BY id")
            queries = cur.fetchall()
            if (n, distinct, lo, hi, len(queries)) != (20000, 20000, 384, 384, 30):
                raise ValueError(f"Unexpected corpus: {n=}, {distinct=}, {lo=}, {hi=}, queries={len(queries)}")
            if len({q for _, q in queries}) != len(queries):
                raise ValueError("Duplicate query vectors")
            cur.execute("""
                SELECT indexname FROM pg_indexes
                WHERE schemaname='pgvector_lab' AND tablename='vectors'
                  AND indexdef ~* 'USING (hnsw|ivfflat)'
            """)
            if cur.fetchall():
                raise ValueError("Unexpected existing ANN indexes; benchmark requires isolated lab")
            cur.execute("SELECT count(*) FROM pgvector_lab.vectors WHERE vector_norm(embedding)=0")
            if cur.fetchone()[0]:
                raise ValueError("Zero corpus vectors")
            cur.execute("SELECT count(*) FROM pgvector_lab.queries WHERE vector_norm(embedding)=0")
            if cur.fetchone()[0]:
                raise ValueError("Zero query vectors")

            def setting(name, value):
                cur.execute("SELECT set_config(%s, %s, true)", (name, str(value)))

            def run(expected=None):
                plans = {}
                for qid, q in queries:
                    cur.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + QUERY, (q, k), prepare=False)
                    plan = cur.fetchone()[0][0]["Plan"]
                    plans[qid] = plan
                    names = index_names(plan)
                    if expected is not None and expected not in names:
                        raise RuntimeError(f"Query {qid}: expected index {expected}, found {names}; plan={plan}")
                    if expected is None and names:
                        raise RuntimeError(f"Exact baseline unexpectedly uses indexes: {names}")
                # Warm every query once; exclude plan inspection and warmup from timing.
                for _, q in queries:
                    cur.execute(QUERY, (q, k), prepare=False)
                    cur.fetchall()
                samples, rankings = [], {}
                for _ in range(repetitions):
                    for qid, q in queries:
                        start = perf_counter()
                        cur.execute(QUERY, (q, k), prepare=False)
                        ids = [row[0] for row in cur.fetchall()]
                        samples.append((perf_counter() - start) * 1000)
                        rankings.setdefault(qid, []).append(ids)
                return samples, rankings, plans

            setting("enable_seqscan", "on")
            setting("enable_indexscan", "off")
            setting("enable_indexonlyscan", "off")
            setting("enable_bitmapscan", "off")
            base_samples, base_rankings, base_plans = run()
            exact = {qid: ranks[0] for qid, ranks in base_rankings.items()}
            for qid, ranks in base_rankings.items():
                if len(exact[qid]) != k or any(set(r) != set(exact[qid]) for r in ranks):
                    raise RuntimeError("Exact rankings unstable or incomplete (possible ties)")
            # Check ties at the exact top-k boundary for every query.
            for _, q in queries:
                cur.execute("""
                    SELECT embedding <=> %s::vector AS distance
                    FROM pgvector_lab.vectors ORDER BY distance LIMIT %s
                """, (q, k+1), prepare=False)
                distances = [r[0] for r in cur.fetchall()]
                if distances[k-1] == distances[k]:
                    raise RuntimeError("Tie at exact top-k boundary; recall is ambiguous")

            baseline = summarize(base_samples)
            result = {
                "postgresql": version, "pgvector": extension,
                "dataset": {"vectors": n, "distinct_vectors": distinct,
                            "dimensions": lo, "bytes": size, "queries": len(queries)},
                "top_k": k, "repetitions": repetitions,
                "timing": "client execute + fetch; single connection, warm cache",
                "planner_policy": {"exact": {"enable_seqscan": "on", "enable_indexscan": "off", "enable_indexonlyscan": "off", "enable_bitmapscan": "off"},
                                   "ann": {"enable_seqscan": "off", "enable_indexscan": "on", "enable_indexonlyscan": "on", "enable_bitmapscan": "off"}},
                "exact": {**baseline, "recall_mean": 1.0,
                          "plan_query_1": base_plans[queries[0][0]]},
                "experiments": [],
            }
            # Controlled ANN experiment: discourage sequential scans.
            # EXPLAIN must still confirm the expected index.
            setting("enable_seqscan", "off")
            setting("enable_indexscan", "on")
            setting("enable_indexonlyscan", "on")
            setting("enable_bitmapscan", "off")
            for algorithm, (index, parameter, values, ddl) in CONFIGS.items():
                start = perf_counter()
                # Identifiers and DDL are fixed constants, never user input.
                cur.execute(f"CREATE INDEX {index} ON pgvector_lab.vectors {ddl}")
                build_ms = (perf_counter() - start) * 1000
                cur.execute("SELECT pg_relation_size(%s::regclass)", (f"pgvector_lab.{index}",))
                index_bytes = cur.fetchone()[0]
                for value in values:
                    setting(parameter, value)
                    samples, rankings, plans = run(index)
                    recalls = [recall_at_k(exact[qid], rank, k)
                               for qid, ranks in rankings.items() for rank in ranks]
                    stats = summarize(samples)
                    result["experiments"].append({
                        "algorithm": algorithm, "parameter": parameter, "value": value,
                        **stats, "recall_mean": statistics.mean(recalls),
                        "recall_min": min(recalls),
                        "speedup_p50": speedup(baseline["p50_ms"], stats["p50_ms"]),
                        "speedup_p95": speedup(baseline["p95_ms"], stats["p95_ms"]),
                        "index_bytes": index_bytes, "build_ms": build_ms,
                        "verified_index_queries": len(plans),
                        "plan_query_1": plans[queries[0][0]],
                        "per_query": [{"id": qid, "exact_ids": exact[qid],
                                       "approximate_ids": ranks,
                                       "recalls": [recall_at_k(exact[qid], r, k) for r in ranks]}
                                      for qid, ranks in rankings.items()],
                    })
                cur.execute(f"DROP INDEX pgvector_lab.{index}")
    return result
