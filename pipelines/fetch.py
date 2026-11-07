"""Stage ``fetch``: download StatsBomb Open Data for the configured competition-seasons.

Output layout (gzip-compressed JSON, about 10x smaller than the source files)::

    data/raw/competitions.json.gz
    data/raw/matches/<competition_id>_<season_id>.json.gz
    data/raw/events/<match_id>.json.gz
    data/raw/lineups/<match_id>.json.gz
    data/raw/manifest.json            # matches selected by the current params

The stage is incremental: files already present are skipped, so re-runs only download what is
missing, and files of matches no longer selected are pruned. Data source: StatsBomb Open Data
(https://github.com/statsbomb/open-data), used under its public licence with attribution.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson
import requests
from requests.adapters import HTTPAdapter

from pipelines.common.config import Paths, get_paths, load_params
from pipelines.common.io import write_json, write_json_gz
from pipelines.common.logging_utils import get_logger
from pipelines.common.stage import stage_run

logger = get_logger(__name__)

USER_AGENT = "footballiq-pipeline/0.1"


class CompetitionNotFoundError(ValueError):
    """Raised when a configured competition-season is not in competitions.json."""


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of one file download."""

    url: str
    status: str  # "downloaded" | "skipped"
    compressed_bytes: int
    source_bytes: int


def resolve_competitions(
    available: list[dict[str, Any]], wanted: list[dict[str, str]]
) -> list[dict[str, Any]]:
    """Match configured ``{competition_name, season_name}`` pairs to competitions.json entries.

    Raises:
        CompetitionNotFoundError: if any configured pair is missing, listing close candidates.
    """
    resolved: list[dict[str, Any]] = []
    for item in wanted:
        name, season = item["competition_name"], item["season_name"]
        matches = [
            c for c in available
            if c["competition_name"] == name and c["season_name"] == season
        ]
        if not matches:
            candidates = sorted(
                {f"{c['competition_name']} {c['season_name']}" for c in available
                 if c["competition_name"] == name}
            )
            raise CompetitionNotFoundError(
                f"'{name} {season}' not found in competitions.json. Available: {candidates}"
            )
        resolved.append(matches[0])
    return resolved


def make_session(pool_size: int) -> requests.Session:
    """Create an HTTP session with a connection pool sized for the worker count."""
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.headers["User-Agent"] = USER_AGENT
    return session


def fetch_json_bytes(
    session: requests.Session, url: str, timeout: float, retries: int
) -> bytes:
    """GET ``url`` and return the body after checking it parses as JSON.

    Retries transient failures with exponential backoff. A 404 is not retried.

    Raises:
        FileNotFoundError: on HTTP 404.
        RuntimeError: when all retries are exhausted.
    """
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            response = session.get(url, timeout=timeout)
            if response.status_code == 404:
                raise FileNotFoundError(url)
            response.raise_for_status()
            orjson.loads(response.content)  # reject truncated or corrupt payloads
            return response.content
        except FileNotFoundError:
            raise
        except (requests.RequestException, orjson.JSONDecodeError) as exc:
            last_error = exc
            wait = min(2**attempt, 30)
            logger.warning("Attempt %d for %s failed (%s); retrying in %ss",
                           attempt + 1, url, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Giving up on {url} after {retries + 1} attempts: {last_error}")


def download_to(
    session: requests.Session, url: str, dest: Path, timeout: float, retries: int,
    overwrite: bool = False,
) -> DownloadResult:
    """Download ``url`` into ``dest`` as gzip JSON unless it already exists."""
    if not overwrite and dest.exists() and dest.stat().st_size > 0:
        return DownloadResult(url, "skipped", dest.stat().st_size, 0)
    payload = fetch_json_bytes(session, url, timeout, retries)
    size = write_json_gz(dest, payload)
    return DownloadResult(url, "downloaded", size, len(payload))


def build_manifest(
    competitions: list[dict[str, Any]], match_lists: dict[tuple[int, int], list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Flatten match lists into one sorted manifest row per match."""
    rows: list[dict[str, Any]] = []
    for comp in competitions:
        key = (comp["competition_id"], comp["season_id"])
        for match in match_lists.get(key, []):
            rows.append({
                "match_id": match["match_id"],
                "competition_id": comp["competition_id"],
                "season_id": comp["season_id"],
                "competition_name": comp["competition_name"],
                "season_name": comp["season_name"],
                "match_date": match.get("match_date"),
                "home_team": (match.get("home_team") or {}).get("home_team_name"),
                "away_team": (match.get("away_team") or {}).get("away_team_name"),
            })
    rows.sort(key=lambda r: r["match_id"])
    return rows


def prune_stale(directory: Path, keep_ids: set[int]) -> int:
    """Delete per-match files whose match id is not in ``keep_ids``; return the count removed."""
    removed = 0
    if not directory.exists():
        return removed
    for path in directory.glob("*.json.gz"):
        stem = path.name.removesuffix(".json.gz")
        if stem.isdigit() and int(stem) not in keep_ids:
            path.unlink()
            removed += 1
    return removed


def run(paths: Paths, params: dict[str, Any]) -> dict[str, Any]:
    """Execute the fetch stage and return its report."""
    cfg = params["data"]
    base = cfg["base_url"].rstrip("/")
    timeout, retries = float(cfg["request_timeout_s"]), int(cfg["retries"])
    workers = int(cfg["download_workers"])
    session = make_session(workers)
    start = time.perf_counter()

    # Competition and match lists are small and may change upstream, so they are always refreshed.
    comp_bytes = fetch_json_bytes(session, f"{base}/competitions.json", timeout, retries)
    write_json_gz(paths.raw / "competitions.json.gz", comp_bytes)
    selected = resolve_competitions(orjson.loads(comp_bytes), cfg["competitions"])

    match_lists: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for comp in selected:
        cid, sid = comp["competition_id"], comp["season_id"]
        body = fetch_json_bytes(session, f"{base}/matches/{cid}/{sid}.json", timeout, retries)
        write_json_gz(paths.raw_matches / f"{cid}_{sid}.json.gz", body)
        match_lists[(cid, sid)] = orjson.loads(body)
        logger.info("%s %s: %d matches", comp["competition_name"], comp["season_name"],
                    len(match_lists[(cid, sid)]))

    manifest = build_manifest(selected, match_lists)
    match_ids = {row["match_id"] for row in manifest}
    pruned = prune_stale(paths.raw_events, match_ids) + prune_stale(paths.raw_lineups, match_ids)

    jobs = []
    for match_id in sorted(match_ids):
        jobs.append((f"{base}/events/{match_id}.json", paths.raw_events / f"{match_id}.json.gz"))
        jobs.append((f"{base}/lineups/{match_id}.json", paths.raw_lineups / f"{match_id}.json.gz"))

    results: list[DownloadResult] = []
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_to, session, url, dest, timeout, retries): url
                   for url, dest in jobs}
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                results.append(future.result())
            except (FileNotFoundError, RuntimeError, OSError) as exc:
                failures.append(f"{futures[future]}: {exc}")
                logger.error("Download failed: %s", exc)
            if done % 200 == 0 or done == len(jobs):
                logger.info("Progress: %d/%d files", done, len(jobs))

    write_json(paths.manifest, manifest)
    elapsed = time.perf_counter() - start
    downloaded = [r for r in results if r.status == "downloaded"]
    source_mb = sum(r.source_bytes for r in downloaded) / 1e6
    report = {
        "competitions": [f"{c['competition_name']} {c['season_name']}" for c in selected],
        "matches": len(manifest),
        "files_total": len(jobs),
        "files_downloaded": len(downloaded),
        "files_skipped": sum(1 for r in results if r.status == "skipped"),
        "files_failed": len(failures),
        "files_pruned": pruned,
        "source_mb_downloaded": round(source_mb, 2),
        "stored_mb": round(sum(r.compressed_bytes for r in results) / 1e6, 2),
        "duration_s": round(elapsed, 2),
        "files_per_s": round(len(downloaded) / elapsed, 3) if elapsed else 0.0,
        "mb_per_s": round(source_mb / elapsed, 3) if elapsed else 0.0,
        "failures": failures[:50],
    }
    if failures:
        raise RuntimeError(f"{len(failures)} downloads failed; first: {failures[0]}")
    return report


def main() -> None:
    """Entry point: ``python -m pipelines.fetch``."""
    paths, params = get_paths(), load_params()
    with stage_run("fetch") as stage:
        report = run(paths, params)
        write_json(paths.reports / "fetch.json", report)
        for key in ("matches", "files_downloaded", "files_skipped", "source_mb_downloaded",
                    "stored_mb", "files_per_s", "mb_per_s"):
            stage.log_metric(key, report[key])
        logger.info("Fetch complete: %s", {k: v for k, v in report.items() if k != "failures"})


if __name__ == "__main__":
    main()
