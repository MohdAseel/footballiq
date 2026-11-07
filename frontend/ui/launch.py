"""Container entry point: start the Prometheus metrics endpoint, then the Streamlit server.

Streamlit has no start-up hook, so without this launcher the metrics port would only open on
the first page view and Prometheus would report the UI as down after every restart. Page scripts
run in the same process and reuse the already started server (``start_metrics_server`` is
idempotent).

Usage: ``python -m ui.launch`` (extra arguments are passed to ``streamlit run``).
"""

from __future__ import annotations

import sys

from streamlit.web import cli as streamlit_cli

from ui.config import load_config
from ui.metrics import start_metrics_server


def main() -> None:
    """Start metrics and hand over to ``streamlit run ui/Home.py``."""
    start_metrics_server(load_config().metrics_port)
    sys.argv = ["streamlit", "run", "ui/Home.py", "--server.port=8501",
                "--server.address=0.0.0.0", *sys.argv[1:]]
    sys.exit(streamlit_cli.main())


if __name__ == "__main__":
    main()
