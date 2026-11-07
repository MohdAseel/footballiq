"""Pipeline Console: DAG status, run history (successes, failures, errors), throughput,
model versions with rollback, retraining trigger, drift and links to MLflow / Grafana."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.api_client import ApiClient
from ui.components import call, dag_dot, footer, setup_page
from ui.config import load_config

THROUGHPUT_KEYS = {
    "preprocess": ["ray_events_per_s", "ray_files_per_s", "ray_mb_per_s",
                   "speedup_vs_sequential"],
    "fetch": ["files_per_s", "mb_per_s"],
}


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
    cols = st.columns(4)
    i = 0
    for stage in stages:
        for metric in THROUGHPUT_KEYS.get(stage["stage"], []):
            value = stage["metrics"].get(metric)
            if value is not None:
                cols[i % 4].metric(f"{stage['stage']} · {metric.replace('_', ' ')}",
                                   f"{value:,.1f}")
                i += 1
    durations = table.dropna(subset=["last_duration_s"]).set_index("stage")["last_duration_s"]
    if not durations.empty:
        st.bar_chart(durations, horizontal=True, x_label="seconds")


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


def monitoring_tab(client: ApiClient) -> None:
    """Drift report, retraining trigger and links to the tool UIs."""
    config = load_config()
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
            st.bar_chart(psi, horizontal=True, x_label="PSI")
    st.subheader("Retraining")
    reason = st.text_input("Reason", value="manual retraining", max_chars=200)
    if st.button("Start pipeline run"):
        result = call(client.trigger_pipeline, reason.strip() or "manual retraining")
        if result:
            (st.success if result["accepted"] else st.warning)(result["message"])
    st.subheader("Tools")
    st.link_button("Open MLflow (experiments and model registry)", config.mlflow_url)
    st.link_button("Open Grafana (live monitoring dashboards)", config.grafana_url)


def main() -> None:
    """Render the console."""
    client = setup_page("Pipeline Console", "pipeline_console")
    tabs = st.tabs(["Overview", "Runs & errors", "Models", "Monitoring"])
    with tabs[0]:
        overview_tab(client)
    with tabs[1]:
        runs_tab(client)
    with tabs[2]:
        models_tab(client)
    with tabs[3]:
        monitoring_tab(client)
    footer()


main()
