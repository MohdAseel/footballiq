"""Stage ``preprocess``: parallel parsing of raw match files with Ray.

Each Ray task parses a batch of matches (events + lineups) with :mod:`pipelines.event_stats`
and returns per-player rows. Outputs (``data/interim``)::

    player_match.parquet      one row per player per match (minutes + raw counters)
    player_positions.parquet  minutes per player, match and StatsBomb position
    matches.parquet           match metadata (competition, season, date, teams)
    xt_grid.json              expected-threat grid learned from label-free move/shot counts

Throughput (files/s, events/s, MB/s) is recorded, together with a sequential baseline on a
sample of matches and a scaling curve (the same sample with 1, 2, 4 ... Ray workers) so the
parallel speedup can be reported.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import ray  # noqa: E402

from pipelines.common.config import Paths, env_int, get_paths, load_params  # noqa: E402
from pipelines.common.io import read_json, read_json_gz, write_json  # noqa: E402
from pipelines.common.logging_utils import get_logger  # noqa: E402
from pipelines.common.stage import stage_run  # noqa: E402
from pipelines.event_stats import process_match, xt_counts  # noqa: E402
from pipelines.xt import add_counts, empty_counts, grid_payload, learn_grid  # noqa: E402

logger = get_logger(__name__)


def parse_batch(
    matches: list[dict[str, Any]], events_dir: str, lineups_dir: str
) -> dict[str, Any]:
    """Parse a batch of matches; failures are reported per match instead of raised."""
    players: list[dict[str, Any]] = []
    positions: list[dict[str, Any]] = []
    failures: list[str] = []
    n_events = 0
    n_bytes = 0
    xt = empty_counts()
    for match in matches:
        match_id = match["match_id"]
        events_path = Path(events_dir) / f"{match_id}.json.gz"
        lineups_path = Path(lineups_dir) / f"{match_id}.json.gz"
        try:
            n_bytes += events_path.stat().st_size + lineups_path.stat().st_size
            events = read_json_gz(events_path)
            lineups = read_json_gz(lineups_path)
            match_players, match_positions = process_match(match, events, lineups)
            add_counts(xt, xt_counts(events))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append(f"{match_id}: {type(exc).__name__}: {exc}")
            continue
        n_events += len(events)
        players.extend(match_players)
        positions.extend(match_positions)
    return {"players": players, "positions": positions, "failures": failures,
            "events": n_events, "bytes": n_bytes, "xt": xt}


@ray.remote
def parse_batch_task(
    matches: list[dict[str, Any]], events_dir: str, lineups_dir: str
) -> dict[str, Any]:
    """Ray task wrapper around :func:`parse_batch`."""
    return parse_batch(matches, events_dir, lineups_dir)


def chunk(items: list[Any], size: int) -> list[list[Any]]:
    """Split ``items`` into consecutive chunks of at most ``size`` elements."""
    return [items[i:i + size] for i in range(0, len(items), max(size, 1))]


def run_ray(
    manifest: list[dict[str, Any]], paths: Paths, num_workers: int, matches_per_task: int
) -> tuple[dict[str, Any], float]:
    """Parse all matches with Ray and return merged results plus wall time."""
    ray.init(num_cpus=num_workers, include_dashboard=False, ignore_reinit_error=True,
             log_to_driver=False, object_store_memory=512 * 1024 * 1024)
    try:
        start = time.perf_counter()
        futures = [
            parse_batch_task.remote(batch, str(paths.raw_events), str(paths.raw_lineups))
            for batch in chunk(manifest, matches_per_task)
        ]
        merged: dict[str, Any] = {"players": [], "positions": [], "failures": [],
                                  "events": 0, "bytes": 0, "xt": empty_counts()}
        done = 0
        while futures:
            ready, futures = ray.wait(futures, num_returns=1)
            result = ray.get(ready[0])
            for key in ("players", "positions", "failures"):
                merged[key].extend(result[key])
            merged["events"] += result["events"]
            merged["bytes"] += result["bytes"]
            add_counts(merged["xt"], result["xt"])
            done += 1
            if done % 25 == 0:
                logger.info("Ray progress: %d batches done, %d pending", done, len(futures))
        return merged, time.perf_counter() - start
    finally:
        ray.shutdown()


def scaling_curve(sample: list[dict[str, Any]], paths: Paths, max_workers: int,
                  matches_per_task: int) -> dict[int, float]:
    """Matches per second on ``sample`` for 1, 2, 4, ... Ray workers (up to ``max_workers``)."""
    curve: dict[int, float] = {}
    workers = 1
    while workers <= max_workers:
        _, seconds = run_ray(sample, paths, workers, max(1, matches_per_task // 2))
        curve[workers] = round(len(sample) / seconds, 3) if seconds else 0.0
        logger.info("Scaling: %d worker(s) -> %.2f matches/s", workers, curve[workers])
        workers *= 2
    return curve


def plot_scaling(curve: dict[int, float], out: Path) -> None:
    """Throughput and speedup versus number of Ray workers."""
    workers = sorted(curve)
    base = curve[workers[0]] or 1.0
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(workers, [curve[w] / base for w in workers], marker="o", label="measured")
    ax.plot(workers, workers, linestyle="--", color="grey", label="ideal (linear)")
    ax.set_xticks(workers)
    ax.set_xlabel("Ray workers")
    ax.set_ylabel("speedup vs 1 worker")
    ax.set_title("Ray preprocessing scaling")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def run(paths: Paths, params: dict[str, Any]) -> dict[str, Any]:
    """Execute the preprocessing stage and return its report."""
    cfg = params["preprocess"]
    manifest = read_json(paths.manifest)
    num_workers = env_int("RAY_NUM_CPUS", int(cfg["num_workers"]))
    num_workers = max(1, min(num_workers, os.cpu_count() or 1))

    # Sequential baseline on a sample, to quantify the parallel speedup.
    sample = manifest[: int(cfg["benchmark_matches"])]
    t0 = time.perf_counter()
    baseline = parse_batch(sample, str(paths.raw_events), str(paths.raw_lineups))
    seq_time = time.perf_counter() - t0
    seq_rate = len(sample) / seq_time if seq_time else 0.0
    logger.info("Sequential baseline: %d matches in %.2fs (%.2f matches/s)",
                len(sample), seq_time, seq_rate)

    scaling_sample = manifest[: int(cfg.get("scaling_matches", 48))]
    curve = scaling_curve(scaling_sample, paths, num_workers, int(cfg["matches_per_task"]))
    paths.reports.mkdir(parents=True, exist_ok=True)
    plot_scaling(curve, paths.reports / "preprocess_scaling.png")

    merged, ray_time = run_ray(manifest, paths, num_workers, int(cfg["matches_per_task"]))
    n_matches = len(manifest)
    failed = len(merged["failures"])
    if failed / max(n_matches, 1) > float(cfg["max_failed_ratio"]):
        raise RuntimeError(f"{failed} matches failed to parse; first: {merged['failures'][:3]}")

    paths.interim.mkdir(parents=True, exist_ok=True)
    players = pd.DataFrame(merged["players"]).sort_values(["match_id", "player_id"])
    positions = pd.DataFrame(merged["positions"]).sort_values(["match_id", "player_id",
                                                              "position"])
    matches = pd.DataFrame(manifest)
    players.to_parquet(paths.interim / "player_match.parquet", index=False)
    positions.to_parquet(paths.interim / "player_positions.parquet", index=False)
    matches.to_parquet(paths.interim / "matches.parquet", index=False)
    xt_grid = learn_grid(merged["xt"])
    write_json(paths.interim / "xt_grid.json", grid_payload(xt_grid))

    ray_rate = (n_matches - failed) / ray_time if ray_time else 0.0
    return {
        "matches": n_matches,
        "matches_failed": failed,
        "failures": merged["failures"][:20],
        "files": 2 * (n_matches - failed),
        "events": merged["events"],
        "input_mb": round(merged["bytes"] / 1e6, 2),
        "player_match_rows": len(players),
        "position_rows": len(positions),
        "ray_workers": num_workers,
        "ray_seconds": round(ray_time, 2),
        "ray_matches_per_s": round(ray_rate, 2),
        "ray_files_per_s": round(2 * ray_rate, 2),
        "ray_events_per_s": round(merged["events"] / ray_time, 1) if ray_time else 0.0,
        "ray_mb_per_s": round(merged["bytes"] / 1e6 / ray_time, 2) if ray_time else 0.0,
        "sequential_sample_matches": len(sample),
        "sequential_matches_per_s": round(seq_rate, 2),
        "speedup_vs_sequential": round(ray_rate / seq_rate, 2) if seq_rate else 0.0,
        "sequential_sample_events": baseline["events"],
        "scaling_sample_matches": len(scaling_sample),
        "scaling_matches_per_s": {str(k): v for k, v in curve.items()},
        "scaling_speedup": {str(k): round(v / (curve[1] or 1.0), 2) for k, v in curve.items()},
        "xt_max": round(float(xt_grid.max()), 5),
    }


def main() -> None:
    """Entry point: ``python -m pipelines.preprocess_ray``."""
    paths, params = get_paths(), load_params()
    with stage_run("preprocess") as stage:
        report = run(paths, params)
        write_json(paths.reports / "preprocess.json", report)
        for key, value in report.items():
            if isinstance(value, (int, float)):
                stage.log_metric(key, value)
        for workers, rate in report["scaling_matches_per_s"].items():
            stage.log_metric(f"scaling_matches_per_s_w{workers}", rate)
        stage.add_artifact(paths.reports / "preprocess_scaling.png")
        logger.info("Preprocess complete: %d events at %.0f events/s with %d Ray workers "
                    "(%.1fx vs sequential)", report["events"], report["ray_events_per_s"],
                    report["ray_workers"], report["speedup_vs_sequential"])


if __name__ == "__main__":
    main()
