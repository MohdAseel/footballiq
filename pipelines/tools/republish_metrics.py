"""Push the latest metrics of every pipeline stage to the Prometheus Pushgateway again.

The Pushgateway keeps pushed metrics in memory (and, with the compose volume, on disk). A fresh
Pushgateway starts empty, so Grafana's pipeline panels would stay empty until each stage runs
again. This tool re-sends the last recorded run of every stage from
``logs/pipeline_history.jsonl``, keeping each stage's real finish time. The pipeline runner calls
it on start-up as well.

Usage (stack running)::

    docker compose run --rm --no-deps pipeline python -m pipelines.tools.republish_metrics
"""

from __future__ import annotations

from pipelines.common.logging_utils import get_logger
from pipelines.common.stage import republish_latest

logger = get_logger(__name__)


def main() -> None:
    """Entry point: ``python -m pipelines.tools.republish_metrics``."""
    count = republish_latest()
    logger.info("Re-published the latest metrics of %d pipeline stages", count)


if __name__ == "__main__":
    main()
