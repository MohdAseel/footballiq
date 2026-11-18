"""Pipeline Console: DAG status, run history (successes, failures, errors), throughput,
model versions with rollback, drift, pipeline runner and retraining, embedded Grafana dashboards
and links to MLflow / Grafana."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.api_client import ApiClient, ApiError
from ui.components import (
    INK,
    OPPOSES,
    PITCH,
    call,
    chart,
    dag_dot,
    footer,
    setup_page,
    show_error,
)
from ui.config import load_config

THROUGHPUT_KEYS = {
    "preprocess": ["ray_events_per_s", "ray_files_per_s", "ray_mb_per_s",
                   "speedup_vs_sequential"],
    "fetch": ["files_per_s", "mb_per_s"],
}
# Plain-language names and number formats for the throughput figures.
THROUGHPUT_LABELS = {
    "ray_events_per_s": ("Events parsed per second (Ray)", "{:,.0f}"),
    "ray_files_per_s": ("Match files parsed per second", "{:,.1f}"),
    "ray_mb_per_s": ("Data parsed per second", "{:,.1f} MB"),
    "speedup_vs_sequential": ("Speed-up over one worker", "{:,.1f}×"),
    "files_per_s": ("Files downloaded per second", "{:,.1f}"),
    "mb_per_s": ("Data downloaded per second", "{:,.1f} MB"),
}


def bar_figure(series: pd.Series, title: str, color: str, threshold: float | None = None
               ) -> go.Figure:
    """Horizontal bars in the FootballIQ style, largest at the top."""
    data = series.sort_values()
    fig = go.Figure(go.Bar(x=data.to_numpy(), y=data.index, orientation="h",
                           marker_color=color, hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    if threshold is not None:
        fig.add_vline(x=threshold, line_color=OPPOSES, line_dash="dash",
                      annotation_text="alert threshold", annotation_position="top")
    fig.update_layout(height=60 + 26 * len(data), bargap=0.3, xaxis={"title": title},
                      margin={"l": 10, "r": 20, "t": 24, "b": 10})
    return fig
# Grafana dashboards provisioned from monitoring/grafana/dashboards (uid -> title).
DASHBOARDS = {"Service health": "fiq-service-health", "Model and drift": "fiq-model-drift",
              "Pipeline": "fiq-pipeline"}
TIME_RANGES = {"Last 15 min": "now-15m", "Last hour": "now-1h", "Last 6 hours": "now-6h",
               "Last day": "now-24h"}


def overview_tab(client: ApiClient) -> None:
    """DAG and per-stage summary."""
    dag = call(client.pipeline_dag)
    if dag:
        st.graphviz_chart(dag_dot(dag), width="stretch")
        st.caption("Green = last run succeeded · red = last run failed · grey = not run yet.")
    stages = call(client.pipeline_stages)
    if not stages:
        return
    table = pd.DataFrame(stages)
    st.dataframe(
        table[["stage", "last_status", "last_run_at", "last_duration_s", "successes",
               "failures", "last_error"]],
        hide_index=True, width="stretch",
        column_config={"stage": "Stage", "last_status": "Last status",
                       "last_run_at": st.column_config.DatetimeColumn("Last run"),
                       "last_duration_s": st.column_config.NumberColumn("Duration (s)",
                                                                        format="%.1f"),
                       "successes": "Successes", "failures": "Failures",
                       "last_error": "Last error"})
    st.subheader("Speed and throughput")
    figures = [(THROUGHPUT_LABELS[m], stage["metrics"].get(m)) for stage in stages
               for m in THROUGHPUT_KEYS.get(stage["stage"], [])]
    figures = [(label, value) for label, value in figures if value]  # skip 0: nothing new
    cols = st.columns(3)
    for i, ((label, fmt), value) in enumerate(figures):
        cols[i % 3].metric(label, fmt.format(value))
    st.caption("A rerun downloads only new files, so download speed shows only when "
               "new data arrived.")
    durations = table.dropna(subset=["last_duration_s"]).set_index("stage")["last_duration_s"]
    if not durations.empty:
        st.markdown("**How long each stage took in its last run**")
        chart(bar_figure(durations, "seconds", INK))


def runs_tab(client: ApiClient) -> None:
    """Run history with a status filter."""
    status = st.segmented_control("Show", ["All", "Successes", "Failures"], default="All")
    mapping = {"All": None, "Successes": "success", "Failures": "failed"}
    result = call(client.pipeline_runs, 200, mapping.get(status or "All"))
    if not result:
        return
    if not result["runs"]:
        st.info("No pipeline runs recorded yet.")
        return
    runs = pd.DataFrame(result["runs"])
    cols = st.columns(3)
    cols[0].metric("Runs shown", len(runs))
    cols[1].metric("Successful", int((runs["status"] == "success").sum()))
    cols[2].metric("Failed", int((runs["status"] == "failed").sum()))
    st.dataframe(
        runs[["started_at", "stage", "status", "duration_s", "pipeline_run_id", "git_commit",
              "host_os", "error"]],
        hide_index=True, width="stretch",
        column_config={"started_at": st.column_config.DatetimeColumn("Started"),
                       "duration_s": st.column_config.NumberColumn("Duration (s)",
                                                                   format="%.1f"),
                       "git_commit": st.column_config.TextColumn("Commit", width="small")})
    failures = runs[runs["status"] == "failed"]
    if not failures.empty:
        st.subheader("Errors")
        for _, row in failures.head(10).iterrows():
            st.error(f"{row['started_at']} · {row['stage']}: {row['error']}")


def model_card_view(card: dict) -> None:
    """Data, metrics per domain, limitations and bias of one model version."""
    model, data, metrics = card.get("model", {}), card.get("data", {}), card.get("metrics", {})
    cols = st.columns(4)
    cols[0].metric("Model type", model.get("family") or "—")
    cols[1].metric("Features", model.get("features") or "—")
    cols[2].metric("Player-seasons", data.get("player_seasons") or "—")
    macro = metrics.get("test_macro_f1")
    cols[3].metric("Test macro-F1", f"{macro:.3f}" if isinstance(macro, float) else "—")
    per_domain = metrics.get("per_domain") or {}
    if per_domain:
        st.dataframe(pd.DataFrame(per_domain).T, width="stretch")
    left, right = st.columns(2)
    with left:
        st.markdown("**Limitations**")
        for item in card.get("limitations", []):
            st.markdown(f"- {item}")
    with right:
        st.markdown("**Known bias**")
        for item in card.get("biases", []):
            st.markdown(f"- {item}")


def models_tab(client: ApiClient) -> None:
    """Served model, version history and rollback."""
    info = call(client.model_info)
    if info:
        cols = st.columns(4)
        cols[0].metric("Served version", info.get("version") or "—")
        cols[1].metric("Model type", info.get("family") or "—")
        cols[2].metric("Test macro-F1", f"{info['metrics'].get('macro_f1', 0):.3f}"
                       if info["metrics"] else "—")
        cols[3].metric("Commit", (info.get("git_commit") or "—")[:8])
    versions = call(client.model_versions)
    if versions:
        table = pd.DataFrame([{**v, "aliases": ", ".join(v["aliases"]),
                               "macro_f1": v["tags"].get("test_macro_f1"),
                               "family": v["tags"].get("model_family")} for v in versions])
        st.dataframe(table[["version", "aliases", "status", "created_at", "macro_f1", "family",
                            "run_id"]], hide_index=True, width="stretch")
    if versions:
        st.subheader("Model card")
        chosen = st.selectbox("Version", [v["version"] for v in versions], key="card_version")
        try:
            card = client.model_card(int(chosen))
        except ApiError as error:
            card = None
            if error.status == 404:                   # versions older than model cards
                st.info(error.message)
            else:
                show_error(error)
        if card:
            model_card_view(card)
    st.subheader("Rollback")
    st.caption("Serve an earlier model version if the current one misbehaves.")
    target = st.selectbox("Version to serve", ["Previous version"]
                          + [v["version"] for v in versions or []])
    confirm = st.checkbox("I understand this changes the model used for every prediction.")
    if st.button("Roll back", disabled=not confirm, type="primary"):
        version = None if target == "Previous version" else int(target)
        result = call(client.rollback, version)
        if result:
            st.success(result["message"])


def runner_section(client: ApiClient) -> None:
    """Pipeline runner state: run in progress, cool-down and recent automatic/manual runs."""
    status = call(client.runner_status)
    if not status:
        return
    if not status["available"]:
        st.info(status.get("message") or "The pipeline runner is not available.")
        return
    current = status.get("current")
    if current:
        kind = "Retraining" if current["retrain"] else "Pipeline run"
        st.warning(f"{kind} **{current['pipeline_run_id']}** is in progress "
                   f"(reason: {current['reason']}). Stage results appear under "
                   "'Runs & errors' as they finish.", icon="⏳")
    else:
        st.success("No pipeline run is in progress.", icon=":material/check_circle:")
    if status.get("cooldown_remaining_s", 0) > 0:
        st.caption(f"Automatic retraining is paused for another "
                   f"{status['cooldown_remaining_s'] / 60:.0f} min after the last run.")
    history = status.get("history") or []
    if history:
        table = pd.DataFrame(history)
        st.dataframe(
            table[["started_at", "pipeline_run_id", "source", "retrain", "reason", "status",
                   "duration_s"]],
            hide_index=True, width="stretch",
            column_config={"started_at": st.column_config.DatetimeColumn("Started"),
                           "pipeline_run_id": "Run", "source": "Triggered by",
                           "retrain": st.column_config.CheckboxColumn("Forced retrain"),
                           "duration_s": st.column_config.NumberColumn("Duration (s)",
                                                                       format="%.0f")})


def drift_tab(client: ApiClient) -> None:
    """Drift report, runner state, retraining trigger and links to the tool UIs."""
    config = load_config()
    st.subheader("Input drift")
    drift = call(client.drift)
    if drift:
        if not drift["ready"]:
            st.info(f"Drift check starts after {drift['min_samples']} predictions "
                    f"({drift['window_size']} so far).")
        else:
            cols = st.columns(3)
            cols[0].metric("Largest drift (PSI)", f"{drift['max_psi']:.3f}")
            cols[1].metric("Alert threshold", drift["threshold"])
            cols[2].metric("Drifted statistics", len(drift["drifted_features"]))
            psi = pd.Series(drift["psi"]).sort_values(ascending=False).head(12)
            chart(bar_figure(psi, "PSI (higher = live inputs differ more from training)",
                             PITCH, threshold=float(drift["threshold"])))
        st.caption("When the largest PSI stays above the threshold, Prometheus raises "
                   "FeatureDriftHigh and retraining starts automatically.")
    st.subheader("Pipeline runner")
    runner_section(client)
    st.subheader("Start a run")
    reason = st.text_input("Reason", value="manual run", max_chars=200)
    retrain = st.checkbox("Retrain on the current data even if nothing changed",
                          help="Without this option only stages whose code, data or settings "
                               "changed are run again.")
    if st.button("Start pipeline run", type="primary"):
        result = call(client.trigger_pipeline, reason.strip() or "manual run", retrain)
        if result:
            (st.success if result["accepted"] else st.warning)(result["message"])
    st.subheader("Tools")
    cols = st.columns(2)
    cols[0].link_button("Open MLflow (experiments and model registry)", config.mlflow_url)
    cols[1].link_button("Open Grafana (live monitoring dashboards)", config.grafana_url)


def dashboards_tab() -> None:
    """Grafana dashboards embedded in the console (near real time)."""
    config = load_config()
    choice = st.segmented_control("Dashboard", list(DASHBOARDS), default="Service health")
    window = st.segmented_control("Time range", list(TIME_RANGES), default="Last hour")
    uid = DASHBOARDS[choice or "Service health"]
    url = (f"{config.grafana_url}/d/{uid}/?orgId=1&kiosk&refresh=10s&theme=light"
           f"&from={TIME_RANGES[window or 'Last hour']}&to=now")
    st.iframe(url, height=980)
    st.caption("Refreshes every 10 seconds. If the panels stay empty, check that Grafana and "
               "Prometheus are running (`docker compose ps`).")
    st.link_button("Open this dashboard in Grafana", url.replace("&kiosk", ""))


def main() -> None:
    """Render the console."""
    client = setup_page("Pipeline Console", "pipeline_console")
    tabs = st.tabs(["Overview", "Runs & errors", "Models", "Drift & retraining",
                    "Live dashboards"], key="console_tabs")
    with tabs[0]:
        overview_tab(client)
    with tabs[1]:
        runs_tab(client)
    with tabs[2]:
        models_tab(client)
    with tabs[3]:
        drift_tab(client)
    with tabs[4]:
        dashboards_tab()
    footer()


main()
