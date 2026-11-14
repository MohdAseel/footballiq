"""Simulate prediction traffic with or without input drift (demo of drift -> alert -> retrain).

Modes:
    normal  replays the statistics of real players (same distribution as training, PSI stays low).
    drift   sends manual inputs from a different distribution: every statistic is spread over its
            typical range and attacking output is multiplied by ``--shift`` (for example data from
            a much more attacking league). The backend's PSI rises above 0.2; after one minute
            Prometheus fires ``FeatureDriftHigh``, Alertmanager calls the backend ``/alerts``
            webhook and the pipeline runner starts a retraining run.
    replay  sends REAL held-out player-seasons of one data domain (for example ``tournament``:
            national-team football, short samples) from ``data/processed/test.parquet``. This
            is genuine distribution shift rather than synthetic noise.

Usage (stack running)::

    docker compose run --rm --no-deps pipeline python -m pipelines.tools.simulate_drift --mode drift
    docker compose run --rm --no-deps pipeline python -m pipelines.tools.simulate_drift \\
        --mode replay --domain tournament
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from pipelines.common.logging_utils import get_logger
from pipelines.tools.api import DEFAULT_API, BackendApi

logger = get_logger("simulate-drift")


def drifted_inputs(features: list[dict[str, Any]], count: int, shift: float,
                   rng: random.Random) -> list[dict[str, float]]:
    """Inputs whose distribution differs from training, clipped to the allowed ranges."""
    rows = []
    for _ in range(count):
        row = {}
        for spec in features:
            value = rng.uniform(spec["typical_low"], spec["typical_high"])
            if spec["group"] == "attacking":
                value *= shift
            row[spec["feature"]] = float(min(max(value, spec["min"]), spec["max"]))
        rows.append(row)
    return rows


def send_drift(api: BackendApi, count: int, shift: float, seed: int, delay: float) -> int:
    """POST drifted manual inputs; return the number of successful predictions."""
    rows = drifted_inputs(api.features(), count, shift, random.Random(seed))
    ok = 0
    for i, stats in enumerate(rows):
        try:
            api.post("/predict", {"stats": stats, "player_name": f"Simulated player {i + 1}"})
            ok += 1
        except httpx.HTTPError as exc:
            logger.warning("Prediction %d failed: %s", i + 1, exc)
        time.sleep(delay)
    return ok


def replay_inputs(test_path: Path, domain: str, features: list[str],
                  count: int, seed: int) -> list[tuple[str, dict[str, float]]]:
    """Real held-out rows of ``domain`` as ``(player name, stats)`` pairs.

    Raises:
        ValueError: if the test table has no rows for ``domain``.
    """
    test = pd.read_parquet(test_path)
    rows = test[test["domain"] == domain]
    if rows.empty:
        known = sorted(test["domain"].unique())
        raise ValueError(f"No held-out rows for domain '{domain}'. Known domains: {known}")
    rows = rows.sample(n=count, replace=len(rows) < count, random_state=seed)
    return [(str(r["player_name"]), {f: float(r[f]) for f in features})
            for _, r in rows.iterrows()]


def send_replay(api: BackendApi, test_path: Path, domain: str, count: int, seed: int,
                delay: float) -> int:
    """POST real held-out rows of one domain; return the number of successful predictions."""
    names = [spec["feature"] for spec in api.features()]
    ok = 0
    for name, stats in replay_inputs(test_path, domain, names, count, seed):
        try:
            api.post("/predict", {"stats": stats, "player_name": f"{name} ({domain})"})
            ok += 1
        except httpx.HTTPError as exc:
            logger.warning("Replay prediction for %s failed: %s", name, exc)
        time.sleep(delay)
    return ok


def send_normal(api: BackendApi, count: int, seed: int, delay: float) -> int:
    """Predict real players (in-distribution traffic); return the number of successes."""
    ok = 0
    for key in api.player_keys(count, seed):
        try:
            api.get(f"/players/{key}/predict")
            ok += 1
        except httpx.HTTPError as exc:
            logger.warning("Prediction for %s failed: %s", key, exc)
        time.sleep(delay)
    return ok


def main(argv: list[str] | None = None) -> int:
    """Send the traffic and print the resulting drift report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default=DEFAULT_API, help="backend base URL incl. /api/v1")
    parser.add_argument("--mode", choices=["drift", "normal", "replay"], default="drift")
    parser.add_argument("--domain", default="tournament",
                        help="data domain replayed in replay mode")
    parser.add_argument("--test-path", type=Path, default=Path("data/processed/test.parquet"),
                        help="held-out table used in replay mode")
    parser.add_argument("--count", type=int, default=150, help="number of predictions")
    parser.add_argument("--shift", type=float, default=2.5,
                        help="multiplier for attacking statistics in drift mode")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay", type=float, default=0.02, help="seconds between requests")
    args = parser.parse_args(argv)

    api = BackendApi(args.api)
    try:
        if args.mode == "drift":
            ok = send_drift(api, args.count, args.shift, args.seed, args.delay)
        elif args.mode == "replay":
            ok = send_replay(api, args.test_path, args.domain, args.count, args.seed,
                             args.delay)
        else:
            ok = send_normal(api, args.count, args.seed, args.delay)
        report = api.get("/monitoring/drift")
    except httpx.HTTPError as exc:
        logger.error("Backend not reachable at %s: %s", args.api, exc)
        return 1
    except (OSError, ValueError) as exc:
        logger.error("Replay input unavailable: %s", exc)
        return 1
    finally:
        api.close()
    logger.info("%d/%d %s predictions sent", ok, args.count, args.mode)
    if report["ready"]:
        logger.info("Largest PSI %.3f (threshold %.2f); drifted statistics: %s",
                    report["max_psi"], report["threshold"],
                    ", ".join(report["drifted_features"]) or "none")
    else:
        logger.info("Drift window has %d inputs; PSI is computed from %d.",
                    report["window_size"], report["min_samples"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
