"""Load test of the prediction path (UI-facing backend -> MLflow model server).

Sends concurrent prediction requests built from real players: ``GET /players/{key}/predict``
and ``POST /predict`` with the same player's statistics. Reports throughput and latency
percentiles; the acceptance criterion is p95 below 1000 ms. Inputs come from real players, so the
test does not create artificial input drift.

Usage (stack running)::

    docker compose run --rm --no-deps pipeline python -m pipelines.tools.load_test \\
        --requests 500 --concurrency 8 --out reports/load_test.json
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from pipelines.common.io import write_json
from pipelines.common.logging_utils import get_logger
from pipelines.tools.api import DEFAULT_API, BackendApi

logger = get_logger("load-test")


def summarize(latencies_s: list[float], errors: int, elapsed_s: float,
              threshold_ms: float) -> dict[str, Any]:
    """Latency percentiles (ms), error rate and throughput of one load test."""
    total = len(latencies_s) + errors
    ms = np.asarray(latencies_s, dtype=float) * 1000.0
    pct = {f"p{q}_ms": round(float(np.percentile(ms, q)), 1) if ms.size else None
           for q in (50, 90, 95, 99)}
    p95 = pct["p95_ms"]
    return {
        "requests": total,
        "succeeded": len(latencies_s),
        "errors": errors,
        "error_rate": round(errors / total, 4) if total else 0.0,
        "duration_s": round(elapsed_s, 2),
        "throughput_rps": round(total / elapsed_s, 1) if elapsed_s > 0 else None,
        "mean_ms": round(float(ms.mean()), 1) if ms.size else None,
        **pct,
        "max_ms": round(float(ms.max()), 1) if ms.size else None,
        "p95_threshold_ms": threshold_ms,
        "passed": bool(p95 is not None and p95 < threshold_ms and errors == 0),
    }


def run_load_test(api: BackendApi, requests: int, concurrency: int,
                  threshold_ms: float, players: int = 300) -> dict[str, Any]:
    """Execute the test and return the summary."""
    keys = api.player_keys(players)
    stats = {key: api.player_stats(key) for key in keys[: max(1, min(60, len(keys) // 2))]}
    jobs: list[tuple[str, str, dict[str, Any] | None]] = []
    for i in range(requests):
        key = keys[i % len(keys)]
        if i % 2 and key in stats:
            jobs.append(("POST", "/predict", {"stats": stats[key]}))
        else:
            jobs.append(("GET", f"/players/{key}/predict", None))

    def call(job: tuple[str, str, dict[str, Any] | None]) -> float | None:
        method, path, body = job
        start = time.perf_counter()
        try:
            response = api.client.request(method, path, json=body)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.debug("%s %s failed: %s", method, path, exc)
            return None
        return time.perf_counter() - start

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(call, jobs))
    elapsed = time.perf_counter() - started
    latencies = [r for r in results if r is not None]
    summary = summarize(latencies, len(results) - len(latencies), elapsed, threshold_ms)
    summary.update(concurrency=concurrency, api=api.base_url,
                   finished_at=datetime.now(UTC).isoformat())
    return summary


def main(argv: list[str] | None = None) -> int:
    """Run the load test; exit 1 when the acceptance criterion is missed and ``--strict``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default=DEFAULT_API, help="backend base URL incl. /api/v1")
    parser.add_argument("--requests", type=int, default=400)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--threshold-ms", type=float, default=1000.0)
    parser.add_argument("--out", type=Path, help="write the summary as JSON")
    parser.add_argument("--strict", action="store_true", help="exit 1 if the test fails")
    args = parser.parse_args(argv)

    api = BackendApi(args.api, timeout=30.0)
    try:
        summary = run_load_test(api, args.requests, args.concurrency, args.threshold_ms)
    except httpx.HTTPError as exc:
        logger.error("Backend not reachable at %s: %s", args.api, exc)
        return 1
    finally:
        api.close()
    logger.info("%d requests, %d errors, %.1f req/s, p50 %s ms, p95 %s ms, p99 %s ms -> %s",
                summary["requests"], summary["errors"], summary["throughput_rps"] or 0,
                summary["p50_ms"], summary["p95_ms"], summary["p99_ms"],
                "PASSED" if summary["passed"] else "FAILED")
    if args.out:
        write_json(args.out, summary)
    return 1 if args.strict and not summary["passed"] else 0


if __name__ == "__main__":
    sys.exit(main())
