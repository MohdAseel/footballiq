"""Model card: a short, human-readable description of one trained model.

The card is built by the ``register`` stage from the stage reports and logged to the model's
training run (``model_card/model_card.json`` and ``model_card.md``), so every registered version
carries its own card: data used, metrics overall and per data domain, limitations and known bias.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

LIMITATIONS = [
    "Men's football only; women's competitions are not part of the training data.",
    "Roles come from the position a player was listed in for most minutes, so tactical nuance "
    "inside a role (for example a ball-playing centre-back) is not a separate class.",
    "Attacking midfielders (AM) are the least reliable role: the rarest class, with the least "
    "stable label (AM players also play as winger, central midfielder or striker, depending on "
    "the formation) and statistics that overlap those roles. Balanced class weights keep AM "
    "recall up at the cost of other attacking players being predicted as AM. Treat an AM "
    "prediction with a low match percentage as a hint and check the next most likely roles.",
    "Per-90 statistics from fewer than about 450 minutes (270 in tournaments) are excluded "
    "because they are too noisy.",
]
BIASES = [
    "Single-club sources (Barcelona in La Liga 2004-2021, Leverkusen, PSG, Champions League "
    "finals) over-represent the style of that club.",
    "Tournament samples are short (at most 7 matches per team), so their statistics vary more.",
    "Event data comes from one provider (StatsBomb); definitions such as pressures or carries "
    "follow its conventions.",
]


def build_model_card(train: dict[str, Any], metrics: dict[str, Any],
                     domains: dict[str, Any], features: dict[str, Any],
                     decision: dict[str, Any]) -> dict[str, Any]:
    """Assemble the card from the train, evaluate, features and register reports."""
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "model": {
            "family": train.get("best_family"),
            "hyperparameters": train.get("best_hyperparameters", {}),
            "calibrated": bool(train.get("calibrated", False)),
            "features": train.get("n_features"),
            "feature_groups": train.get("feature_groups", []),
            "train_run_id": train.get("run_id"),
            "git_commit": train.get("git_commit"),
        },
        "data": {
            "player_seasons": features.get("rows"),
            "train_rows": train.get("train_rows"),
            "test_rows": metrics.get("test_rows"),
            "class_counts": features.get("class_counts", {}),
            "domain_counts": features.get("domain_counts", {}),
            "source": "StatsBomb Open Data (men's competitions since 2003)",
        },
        "metrics": {
            "cv_macro_f1": train.get("cv_macro_f1"),
            "test_macro_f1": metrics.get("macro_f1"),
            "test_top2_accuracy": metrics.get("top2_accuracy"),
            "test_accuracy": metrics.get("accuracy"),
            "per_role_f1": {k.removeprefix("f1_"): v for k, v in metrics.items()
                            if k.startswith("f1_")},
            "per_domain": domains,
            "explanation_latency_ms": train.get("explanation_latency_ms"),
        },
        "registry": {
            "registered": decision.get("registered"),
            "promoted": decision.get("promoted"),
            "reason": decision.get("reason"),
            "version": decision.get("version"),
        },
        "intended_use": "Describe a player's on-pitch role from event statistics for scouting "
                        "and analysis. Not a substitute for watching the player.",
        "limitations": LIMITATIONS,
        "biases": BIASES,
    }


def render_markdown(card: dict[str, Any]) -> str:
    """Plain Markdown version of the card for reading in the MLflow UI."""
    model, data, metrics = card["model"], card["data"], card["metrics"]
    lines = [
        "# FootballIQ role classifier - model card",
        "",
        f"- Model: {model['family']} {model['hyperparameters']} "
        f"(calibrated: {model['calibrated']}), {model['features']} features",
        f"- Commit: {model['git_commit']} - training run {model['train_run_id']}",
        f"- Data: {data['player_seasons']} player-seasons ({data['train_rows']} train / "
        f"{data['test_rows']} test), {data['source']}",
        "",
        "## Metrics",
        f"- CV macro-F1 {metrics['cv_macro_f1']} - test macro-F1 {metrics['test_macro_f1']} - "
        f"top-2 accuracy {metrics['test_top2_accuracy']}",
        "",
        "| Domain | Rows | Accuracy | Macro-F1 | Top-2 |",
        "|---|---|---|---|---|",
    ]
    for domain, values in metrics["per_domain"].items():
        lines.append(f"| {domain} | {values['rows']} | {values['accuracy']} | "
                     f"{values['macro_f1']} | {values['top2_accuracy']} |")
    lines += ["", "## Intended use", card["intended_use"], "", "## Limitations"]
    lines += [f"- {item}" for item in card["limitations"]]
    lines += ["", "## Known bias"]
    lines += [f"- {item}" for item in card["biases"]]
    return "\n".join(lines) + "\n"
