"""Tests for the extended features: xT, pass network, zones, data cards, domains, fair gate."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pipelines import evaluate, register, train
from pipelines.common.config import domain_lookup, n_jobs
from pipelines.event_stats import (
    XT_CELLS,
    betweenness,
    pass_network,
    player_event_counts,
    xt_cell,
    xt_counts,
    zone_index,
)
from pipelines.features import zone_features
from pipelines.validate import data_cards
from pipelines.xt import grid_from_payload, grid_payload, learn_grid


def _pass(player: int, recipient: int | None, start: list[float], end: list[float],
          team: str = "A", **extra: object) -> dict:
    """Minimal completed open-play pass event."""
    detail = {"end_location": end, **extra}
    if recipient is not None:
        detail["recipient"] = {"id": recipient}
    return {"id": f"p{player}-{start}", "type": {"name": "Pass"}, "period": 1,
            "player": {"id": player}, "team": {"name": team}, "location": start,
            "pass": detail}


def test_cells_and_zones_are_clamped() -> None:
    assert xt_cell([0, 0]) == 0
    assert xt_cell([120, 80]) == XT_CELLS - 1
    assert xt_cell([-3, 85]) == 7
    assert zone_index([0, 0]) == 0 and zone_index([119, 79]) == 17
    assert zone_index([50, 40]) == 2 * 3 + 1          # band 2, central lane


def test_xt_grid_rewards_shooting_cells() -> None:
    shot = {"id": "s1", "type": {"name": "Shot"}, "period": 1, "location": [115, 40],
            "shot": {"outcome": {"name": "Goal"}, "statsbomb_xg": 0.4}}
    events = [_pass(1, 2, [30, 40], [112, 40]), shot]
    counts = xt_counts(events)
    assert counts["shots"].sum() == 1 and counts["moves"].sum() == 1
    xt = learn_grid(counts)
    assert xt[xt_cell([115, 40])] == pytest.approx(1.0)          # every shot there scored
    assert 0 < xt[xt_cell([30, 40])] <= xt[xt_cell([115, 40])]   # moves lead to the shot
    assert np.allclose(grid_from_payload(grid_payload(xt)), xt)


def test_betweenness_of_a_chain() -> None:
    weights = np.array([[0, 5, 0], [0, 0, 5], [0, 0, 0]], dtype=float)
    assert betweenness(weights).tolist() == [0.0, 0.5, 0.0]   # middle player links 0 -> 2
    assert betweenness(np.zeros((2, 2))).tolist() == [0.0, 0.0]


def test_pass_network_shares_sum_to_one() -> None:
    events = [_pass(1, 2, [30, 40], [50, 40]), _pass(2, 3, [50, 40], [70, 40]),
              _pass(2, 3, [50, 40], [80, 30]), _pass(9, 8, [20, 20], [40, 20], team="B")]
    net = pass_network(events)
    team_a = [net[p]["net_pass_share"] for p in (1, 2, 3)]
    assert sum(team_a) == pytest.approx(1.0)
    assert net[2]["net_betweenness"] > 0 and net[9]["net_pass_share"] == 1.0


def test_new_counters_from_events() -> None:
    shot = {"id": "s1", "type": {"name": "Shot"}, "period": 1, "player": {"id": 2},
            "location": [110, 40], "shot": {"outcome": {"name": "Saved"}, "statsbomb_xg": 0.3}}
    events = [
        _pass(1, 2, [70, 40], [90, 40], shot_assist=True, assisted_shot_id="s1"),
        shot,
        {"id": "c1", "type": {"name": "Carry"}, "period": 1, "player": {"id": 1},
         "location": [95, 30], "carry": {"end_location": [105, 35]}},
        {"id": "pr", "type": {"name": "Pressure"}, "period": 1, "player": {"id": 3},
         "location": [70, 40], "counterpress": True},
        {"id": "br", "type": {"name": "Ball Recovery"}, "period": 1, "player": {"id": 3},
         "location": [75, 40]},
    ]
    counts = player_event_counts(events)
    assert counts[1]["xa"] == pytest.approx(0.3)
    assert counts[1]["final_third_entries"] == 1 and counts[1]["carries_into_box"] == 1
    assert counts[2]["shot_dist_sum"] == pytest.approx(10.0)
    assert counts[3]["counterpressures"] == 1 and counts[3]["high_regains"] == 1
    net_cells = [k for k, v in counts[1].items() if k.startswith("xtn_") and v]
    assert len(net_cells) == 4 and sum(counts[1][k] for k in net_cells) == 0


def test_zone_features_shares_and_summaries() -> None:
    counts = pd.DataFrame([[0] * 18, [1] * 18], columns=[f"zone_{i:02d}" for i in range(18)])
    counts.iloc[0, 1] = 10                                   # all touches: own third, centre
    out = zone_features(counts)
    assert out.loc[0, "def_third_share"] == 1.0 and out.loc[0, "central_share"] == 1.0
    assert out.loc[0, "zone_entropy"] == pytest.approx(0.0)
    assert out.loc[1, "zone_entropy"] == pytest.approx(1.0)
    assert out.loc[1, "att_third_share"] == pytest.approx(6 / 18)


def test_domain_lookup_and_n_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    params = {"data": {"competitions": [
        {"competition_name": "La Liga", "season_name": "2015/2016", "domain": "club_full"},
        {"competition_name": "UEFA Euro", "season_name": "2024", "domain": "tournament"}]}}
    assert domain_lookup(params)[("UEFA Euro", "2024")] == "tournament"
    monkeypatch.setenv("FIQ_N_JOBS", "0")
    assert n_jobs() == 1
    monkeypatch.delenv("FIQ_N_JOBS")
    assert n_jobs() == 4


def test_data_cards_flag_single_club_sources() -> None:
    manifest = [{"competition_name": "La Liga", "season_name": "2009/2010", "match_id": i,
                 "home_team": "Barcelona", "away_team": f"T{i}", "match_date": f"2009-0{i}-01"}
                for i in range(1, 5)]
    cards = data_cards(manifest, {("La Liga", "2009/2010"): "club_team"})
    card = cards["sources"][0]
    assert card["top_team"] == "Barcelona" and card["top_team_share"] == 1.0
    assert cards["domains"]["club_team"] == {"sources": 1, "matches": 4}
    assert "one club" in card["note"]


def test_domain_metrics_and_group_importance() -> None:
    test = pd.DataFrame({"role": ["CB", "CF", "CB", "CF"],
                         "domain": ["club_full", "club_full", "tournament", "tournament"]})
    proba = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.2, 0.7, 0.1], [0.3, 0.6, 0.1]])
    table = evaluate.domain_metrics(test, proba, ["CB", "CF", "DM"])
    assert table["club_full"]["accuracy"] == 1.0 and table["tournament"]["accuracy"] == 0.5
    assert table["tournament"]["rows"] == 2
    perm = pd.Series({"goals_p90": 0.1, "shots_p90": 0.05, "tackles_p90": 0.02})
    groups = evaluate.group_importance(perm)
    assert groups["attacking"] == pytest.approx(0.15) and groups.index[0] == "attacking"


def test_calibrated_pipeline_and_serving_threads() -> None:
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (30, 3)), rng.normal(3, 1, (30, 3))])
    y = np.array(["CB"] * 30 + ["CF"] * 30)
    hp = {"n_estimators": 10, "max_depth": 3, "min_samples_leaf": 1}
    pipe = train.make_pipeline("random_forest", hp, seed=0, calibrate=True).fit(X, y)
    train.set_serving_threads(pipe)
    assert all(est.n_jobs == 1 for est in train.base_estimators(pipe[-1]))
    assert train.model_importance(pipe, ["a", "b", "c"]) is not None
    assert train.explanation_latency_ms(pipe, X, X.mean(axis=0)) > 0


class _FakeChampion:
    """Pyfunc-like champion that only knows two features and always predicts CB."""

    def __init__(self) -> None:
        schema = SimpleNamespace(input_names=lambda: ["a", "b"])
        self.metadata = SimpleNamespace(get_input_schema=lambda: schema)
        self.seen: list[str] = []

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        self.seen = list(frame.columns)
        return pd.DataFrame({"predicted_role": ["CB"] * len(frame)})


def test_champion_is_rescored_on_the_new_test_set() -> None:
    test = pd.DataFrame({"a": [1.0, 2.0], "b": [0.0, 1.0], "c": [5.0, 6.0],
                         "role": ["CB", "CF"]})
    champion = _FakeChampion()
    score = register.rescore_champion(champion, test)
    assert champion.seen == ["a", "b"]                 # extra new features are not sent
    assert score == pytest.approx(1 / 3)               # f1 CB = 2/3, f1 CF = 0
    with pytest.raises(KeyError):
        register.rescore_champion(champion, test.drop(columns=["b"]))


def test_replay_inputs_use_real_rows_of_one_domain(tmp_path) -> None:  # noqa: ANN001
    from pipelines.tools.simulate_drift import replay_inputs

    table = pd.DataFrame({"player_name": ["A", "B", "C"], "goals_p90": [0.1, 0.5, 0.9],
                          "domain": ["club_full", "tournament", "tournament"]})
    path = tmp_path / "test.parquet"
    table.to_parquet(path)
    rows = replay_inputs(path, "tournament", ["goals_p90"], count=4, seed=0)
    assert len(rows) == 4 and {name for name, _ in rows} <= {"B", "C"}
    with pytest.raises(ValueError, match="Known domains"):
        replay_inputs(path, "women", ["goals_p90"], count=1, seed=0)


def test_gate_scores_champion_only_on_unseen_players() -> None:
    test = pd.DataFrame({"player_id": [1, 2, 3], "role": ["CB", "CF", "CB"]})
    assert register.unseen_rows(test, {1, 3})["player_id"].tolist() == [2]
    score, source = register.champion_score_on(test, "m", "champion", 0.7, None)
    assert score == 0.7 and "unknown" in source
    score, source = register.champion_score_on(test, "m", "champion", 0.7, {1})
    assert score == 0.7 and "only 2 unseen" in source


def test_oof_predictions_cover_every_player() -> None:
    rng = np.random.default_rng(1)
    roles = ["CB", "CF", "DM"]
    players = pd.DataFrame({
        "role": np.repeat(roles, 20), "player_id": np.arange(60),
        "f1": np.concatenate([rng.normal(i * 3, 0.5, 20) for i in range(3)]),
        "f2": rng.normal(0, 1, 60)})
    out = train.oof_predictions("logreg", {"C": 1.0}, 0, False, players, ["f1", "f2"], 3)
    assert list(out.columns) == ["prob_CB", "prob_CF", "prob_DM", "predicted_role",
                                 "predicted_confidence"]
    assert np.allclose(out[["prob_CB", "prob_CF", "prob_DM"]].sum(axis=1), 1.0)
    assert (out["predicted_role"] == players["role"]).mean() > 0.9


def test_model_card_contents_and_markdown() -> None:
    from pipelines.model_card import build_model_card, render_markdown

    card = build_model_card(
        {"best_family": "logreg", "best_hyperparameters": {"C": 0.1}, "n_features": 46,
         "run_id": "r1", "git_commit": "abc", "cv_macro_f1": 0.8, "train_rows": 100},
        {"macro_f1": 0.81, "top2_accuracy": 0.96, "accuracy": 0.87, "f1_AM": 0.4,
         "test_rows": 30},
        {"tournament": {"rows": 10, "accuracy": 0.8, "macro_f1": 0.7, "top2_accuracy": 0.9}},
        {"rows": 130, "class_counts": {"AM": 5}}, {"registered": True, "version": "4"})
    assert card["metrics"]["per_role_f1"] == {"AM": 0.4}
    assert card["registry"]["version"] == "4" and card["limitations"]
    text = render_markdown(card)
    assert "| tournament | 10 |" in text and "Known bias" in text
