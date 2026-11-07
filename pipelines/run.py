"""Run the full DVC pipeline under one pipeline run id and record the overall outcome.

Usage (inside the pipeline container)::

    python -m pipelines.run            # dvc repro
    python -m pipelines.run --force    # extra arguments are passed to dvc repro
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime

from pipelines.common.logging_utils import get_logger
from pipelines.common.stage import stage_run

logger = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Execute ``dvc repro`` with a shared ``PIPELINE_RUN_ID``; return its exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    run_id = os.environ.get("PIPELINE_RUN_ID") or "run-" + datetime.now(UTC).strftime(
        "%Y%m%d-%H%M%S")
    os.environ["PIPELINE_RUN_ID"] = run_id
    logger.info("Pipeline run %s: dvc repro %s", run_id, " ".join(args))
    try:
        with stage_run("pipeline"):
            subprocess.run(["dvc", "repro", *args], check=True)
    except subprocess.CalledProcessError as exc:
        logger.error("Pipeline run %s failed with exit code %s", run_id, exc.returncode)
        return exc.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
