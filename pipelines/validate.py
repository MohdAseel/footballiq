"""Stage ``validate_raw``: data-quality gate on the raw StatsBomb download.

Checks:
* every manifest match has both an events file and a lineups file (completeness),
* a seeded random sample of matches passes structural schema checks (keys, types, coordinates).

The stage fails when the share of missing or malformed matches exceeds the configured limits,
so later stages never run on broken input. It also writes ``reports/data_cards.json``: one card
per competition-season (domain, matches, teams, date range and one-team coverage bias) plus
per-domain totals, so the bias of each data source is documented next to the data.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

from pipelines.common.config import Paths, domain_lookup, get_paths, load_params
from pipelines.common.io import read_json, read_json_gz, write_json
from pipelines.common.logging_utils import get_logger
from pipelines.common.stage import stage_run

logger = get_logger(__name__)

REQUIRED_EVENT_KEYS = ("id", "index", "period", "minute", "second", "type", "team")
REQUIRED_PLAYER_KEYS = ("player_id", "player_name", "positions")
PITCH_X, PITCH_Y = 120.0, 80.0


class DataValidationError(ValueError):
    """Raised when raw data quality is below the configured thresholds."""


def check_events(events: Any) -> list[str]:
    """Return schema problems found in one match's event list (empty list = valid)."""
    if not isinstance(events, list) or not events:
        return ["events is not a non-empty list"]
    problems: list[str] = []
    for event in events:
        missing = [k for k in REQUIRED_EVENT_KEYS if k not in event]
        if missing:
            problems.append(f"event {event.get('id', '?')} missing {missing}")
        location = event.get("location")
        if location is not None and (
            len(location) < 2
            or not (-1 <= location[0] <= PITCH_X + 1 and -1 <= location[1] <= PITCH_Y + 1)
        ):
            problems.append(f"event {event.get('id', '?')} has out-of-pitch location {location}")
        if len(problems) >= 10:
            break
    return problems


def check_lineups(lineups: Any) -> list[str]:
    """Return schema problems found in one match's lineups (empty list = valid)."""
    if not isinstance(lineups, list) or len(lineups) != 2:
        return ["lineups must list exactly two teams"]
    problems: list[str] = []
    for team in lineups:
        players = team.get("lineup")
        if not isinstance(players, list) or len(players) < 11:
            problems.append(f"team {team.get('team_name')} has fewer than 11 players")
            continue
        for player in players:
            missing = [k for k in REQUIRED_PLAYER_KEYS if k not in player]
            if missing:
                problems.append(f"player {player.get('player_id')} missing {missing}")
            for spell in player.get("positions", []):
                if "position" not in spell or "from" not in spell:
                    problems.append(f"player {player.get('player_id')} has a malformed position")
    return problems


DOMAIN_NOTES = {
    "club_full": "Complete (or near complete) league season: every team is covered.",
    "club_team": "Only one club's matches are published: about half of the players belong to "
                 "that club, so its playing style is over-represented.",
    "tournament": "National-team tournament: at most 7 matches per team, so a lower minimum "
                  "of minutes applies and per-90 rates are noisier.",
}


def data_cards(manifest: list[dict[str, Any]],
               domains: dict[tuple[str, str], str]) -> dict[str, Any]:
    """Describe every competition-season and domain in the manifest.

    ``top_team_share`` is the share of matches that involve the most frequent team; values
    close to 1 reveal single-club coverage.
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in manifest:
        groups.setdefault((row["competition_name"], row["season_name"]), []).append(row)
    cards = []
    for (competition, season), rows in sorted(groups.items()):
        teams = Counter(t for r in rows for t in (r.get("home_team"), r.get("away_team")) if t)
        top_team, top_count = teams.most_common(1)[0] if teams else ("", 0)
        dates = sorted(r["match_date"] for r in rows if r.get("match_date"))
        domain = domains.get((competition, season), "unknown")
        cards.append({
            "competition": competition,
            "season": season,
            "domain": domain,
            "matches": len(rows),
            "teams": len(teams),
            "top_team": top_team,
            "top_team_share": round(top_count / max(len(rows), 1), 3),
            "first_match": dates[0] if dates else None,
            "last_match": dates[-1] if dates else None,
            "note": DOMAIN_NOTES.get(domain, ""),
        })
    totals: dict[str, dict[str, int]] = {}
    for card in cards:
        entry = totals.setdefault(card["domain"], {"sources": 0, "matches": 0})
        entry["sources"] += 1
        entry["matches"] += card["matches"]
    return {"sources": cards, "domains": totals,
            "notes": {**DOMAIN_NOTES, "scope": "Men's football only; women's competitions "
                                               "are out of scope for this model."}}


def validate(paths: Paths, params: dict[str, Any]) -> dict[str, Any]:
    """Run all checks and return the validation report."""
    cfg = params["validate"]
    manifest = read_json(paths.manifest)
    match_ids = [row["match_id"] for row in manifest]

    missing: list[int] = []
    for match_id in match_ids:
        for folder in (paths.raw_events, paths.raw_lineups):
            if not (folder / f"{match_id}.json.gz").exists():
                missing.append(match_id)
                break

    available = [m for m in match_ids if m not in set(missing)]
    rng = random.Random(params["seed"])
    sample = rng.sample(available, min(int(cfg["sample_size"]), len(available)))
    schema_errors: dict[int, list[str]] = {}
    n_events = 0
    for match_id in sample:
        try:
            events = read_json_gz(paths.raw_events / f"{match_id}.json.gz")
            lineups = read_json_gz(paths.raw_lineups / f"{match_id}.json.gz")
        except (OSError, ValueError) as exc:
            schema_errors[match_id] = [f"unreadable: {exc}"]
            continue
        n_events += len(events) if isinstance(events, list) else 0
        problems = check_events(events) + check_lineups(lineups)
        if problems:
            schema_errors[match_id] = problems[:5]

    n = max(len(match_ids), 1)
    report = {
        "matches": len(match_ids),
        "missing_matches": len(missing),
        "missing_ratio": round(len(missing) / n, 5),
        "sampled_matches": len(sample),
        "sampled_events": n_events,
        "schema_error_matches": len(schema_errors),
        "schema_error_ratio": round(len(schema_errors) / max(len(sample), 1), 5),
        "examples": {str(k): v for k, v in list(schema_errors.items())[:10]},
        "missing_examples": missing[:20],
    }
    report["passed"] = int(
        report["missing_ratio"] <= cfg["max_missing_ratio"]
        and report["schema_error_ratio"] <= cfg["max_schema_error_ratio"]
    )
    return report


def main() -> None:
    """Entry point: ``python -m pipelines.validate``."""
    paths, params = get_paths(), load_params()
    with stage_run("validate_raw") as stage:
        report = validate(paths, params)
        out: Path = paths.reports / "validation_raw.json"
        write_json(out, report)
        cards = data_cards(read_json(paths.manifest), domain_lookup(params))
        write_json(paths.reports / "data_cards.json", cards)
        for domain, totals in cards["domains"].items():
            stage.log_metric(f"matches_{domain}", totals["matches"])
        for key in ("matches", "missing_matches", "sampled_events", "schema_error_matches",
                    "passed"):
            stage.log_metric(key, report[key])
        if not report["passed"]:
            raise DataValidationError(f"Raw data failed validation: {report}")
        logger.info("Raw data validation passed: %d matches, %d sampled events",
                    report["matches"], report["sampled_events"])


if __name__ == "__main__":
    main()
