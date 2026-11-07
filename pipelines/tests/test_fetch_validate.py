"""Tests for the fetch and raw-validation stages (no network access)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
import requests

from pipelines import fetch, validate
from pipelines.common.config import Paths

COMPETITIONS = [
    {"competition_id": 2, "season_id": 27, "competition_name": "Premier League",
     "season_name": "2015/2016"},
    {"competition_id": 2, "season_id": 44, "competition_name": "Premier League",
     "season_name": "2003/2004"},
]


def test_resolve_competitions_by_name() -> None:
    wanted = [{"competition_name": "Premier League", "season_name": "2015/2016"}]
    assert fetch.resolve_competitions(COMPETITIONS, wanted)[0]["season_id"] == 27


def test_resolve_competitions_reports_candidates() -> None:
    wanted = [{"competition_name": "Premier League", "season_name": "1999/2000"}]
    with pytest.raises(fetch.CompetitionNotFoundError, match="2003/2004"):
        fetch.resolve_competitions(COMPETITIONS, wanted)


def test_build_manifest_sorted() -> None:
    matches = {(2, 27): [{"match_id": 9, "home_team": {"home_team_name": "A"}},
                         {"match_id": 3, "away_team": {"away_team_name": "B"}}]}
    rows = fetch.build_manifest(COMPETITIONS[:1], matches)
    assert [r["match_id"] for r in rows] == [3, 9]
    assert rows[1]["home_team"] == "A" and rows[0]["away_team"] == "B"


def test_prune_stale(tmp_path: Path) -> None:
    for name in ("1.json.gz", "2.json.gz", "notes.json.gz"):
        (tmp_path / name).write_bytes(b"x")
    assert fetch.prune_stale(tmp_path, {1}) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1.json.gz", "notes.json.gz"]


class _FakeResponse:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(self, status: int, body: bytes) -> None:
        self.status_code, self.content = status, body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class _FlakySession:
    """Fails once with a server error, then succeeds."""

    def __init__(self) -> None:
        self.calls = 0

    def get(self, url: str, timeout: float) -> _FakeResponse:
        self.calls += 1
        return _FakeResponse(503, b"") if self.calls == 1 else _FakeResponse(200, b"[1, 2]")


def test_download_retries_and_skips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch.time, "sleep", lambda _: None)
    session = _FlakySession()
    dest = tmp_path / "a.json.gz"
    result = fetch.download_to(session, "http://x/a.json", dest, timeout=1, retries=2)
    assert result.status == "downloaded" and session.calls == 2
    assert json.loads(gzip.decompress(dest.read_bytes())) == [1, 2]
    again = fetch.download_to(session, "http://x/a.json", dest, timeout=1, retries=2)
    assert again.status == "skipped" and session.calls == 2


def test_download_404_not_retried(tmp_path: Path) -> None:
    class Missing:
        def get(self, url: str, timeout: float) -> _FakeResponse:
            return _FakeResponse(404, b"")

    with pytest.raises(FileNotFoundError):
        fetch.download_to(Missing(), "http://x/b.json", tmp_path / "b.json.gz", 1, 3)


def test_schema_checks_detect_problems(match_data) -> None:
    _, events, lineups = match_data
    assert validate.check_events(events) == []
    assert validate.check_lineups(lineups) == []
    assert validate.check_events([]) != []
    bad = [dict(events[0], location=[500, 40])]
    assert "out-of-pitch" in validate.check_events(bad)[0]
    assert validate.check_lineups(lineups[:1]) != []


def test_validate_report(raw_repo: Paths) -> None:
    params = {"seed": 1, "validate": {"sample_size": 5, "max_missing_ratio": 0.0,
                                      "max_schema_error_ratio": 0.0}}
    report = validate.validate(raw_repo, params)
    assert report["passed"] == 1 and report["matches"] == 2
    (raw_repo.raw_events / "1002.json.gz").unlink()
    report = validate.validate(raw_repo, params)
    assert report["passed"] == 0 and report["missing_matches"] == 1
