import argparse
import json
from getpass import getpass
from pathlib import Path

import psycopg
from eka.evaluation.ann_benchmark import benchmark

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    with psycopg.connect(host="127.0.0.1", port=5433, dbname="eka",
                         user="eka_dev", password=getpass("PostgreSQL eka_dev password: "),
                         autocommit=True, connect_timeout=5) as conn:
        report = benchmark(conn, repetitions=args.repetitions)
    path = Path("reports/ann_benchmark.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("EXACT", report["exact"]["p50_ms"], report["exact"]["p95_ms"])
    for row in report["experiments"]:
        print(f"{row['algorithm']} {row['value']}: recall={row['recall_mean']:.4f}, "
              f"p50={row['p50_ms']:.3f} ms, p95={row['p95_ms']:.3f} ms, "
              f"speedup={row['speedup_p50']:.2f}x")
    print(f"ANN BENCHMARK COMPLETED: {path}")

if __name__ == "__main__":
    main()
