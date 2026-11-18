"""Stage ``lint_test``: static checks and unit tests as the CI gate before ``register``.

Runs ``ruff check`` and the unit-test suite (pytest; tests that need running services are
excluded with ``-m "not integration"``). Writes:

* ``reports/tests/junit.xml``  - full pytest results (source of the test report,
  ``docs/report/body/testing.tex``),
* ``reports/tests/summary.json`` - counts only, deterministic, so ``register`` re-runs only when
  the outcome changes.

Any lint finding, failing test or test error fails the stage, so ``dvc repro`` stops before a
model can be registered and deployed.
"""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from pipelines.common.config import get_paths
from pipelines.common.io import write_json
from pipelines.common.logging_utils import get_logger
from pipelines.common.stage import stage_run

logger = get_logger(__name__)


class QualityGateError(RuntimeError):
    """Lint findings or failing tests."""


def parse_junit(path: Path) -> dict[str, int]:
    """Totals from a pytest JUnit XML report."""
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    totals = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for suite in suites:
        for key in totals:
            totals[key] += int(suite.get(key, 0))
    totals["passed"] = totals["tests"] - totals["failures"] - totals["errors"] - totals["skipped"]
    return totals


def run_ruff(root: Path) -> list[dict[str, Any]]:
    """Ruff findings for the repository (empty list when clean)."""
    result = subprocess.run(["ruff", "check", ".", "--output-format", "json"], cwd=root,
                            capture_output=True, text=True, check=False)
    if result.returncode not in (0, 1):
        raise QualityGateError(f"ruff could not run: {result.stderr.strip()}")
    return json.loads(result.stdout or "[]")


def run_pytest(root: Path, junit: Path) -> int:
    """Run the unit tests and write the JUnit report; return pytest's exit code."""
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
           "-m", "not integration", f"--junitxml={junit}"]
    return subprocess.run(cmd, cwd=root, check=False).returncode


def main() -> None:
    """Entry point: ``python -m pipelines.lint_test``."""
    paths = get_paths()
    out_dir = paths.reports / "tests"
    out_dir.mkdir(parents=True, exist_ok=True)
    junit = out_dir / "junit.xml"
    with stage_run("lint_test") as stage:
        findings = run_ruff(paths.root)
        for item in findings[:20]:
            logger.error("ruff %s %s:%s %s", item.get("code"), item.get("filename"),
                         (item.get("location") or {}).get("row"), item.get("message"))
        exit_code = run_pytest(paths.root, junit)
        totals = parse_junit(junit) if junit.exists() else {
            "tests": 0, "failures": 0, "errors": 1, "skipped": 0, "passed": 0}
        summary = {**totals, "ruff_findings": len(findings),
                   "gate_passed": not findings and exit_code == 0 and totals["tests"] > 0}
        write_json(out_dir / "summary.json", summary)
        for key in ("tests", "passed", "failures", "errors", "skipped", "ruff_findings"):
            stage.log_metric(key, summary[key])
        stage.add_artifact(junit)
        logger.info("Tests: %d passed, %d failed, %d errors, %d skipped; ruff findings: %d",
                    totals["passed"], totals["failures"], totals["errors"], totals["skipped"],
                    len(findings))
        if not summary["gate_passed"]:
            raise QualityGateError(
                f"quality gate failed: {totals['failures']} failed, {totals['errors']} errors, "
                f"{len(findings)} lint findings (pytest exit code {exit_code})")


if __name__ == "__main__":
    main()
