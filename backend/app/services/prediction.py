"""Turn raw model-server output into the API's prediction response."""

from __future__ import annotations

from typing import Any

import pandas as pd

from app.services.bundle import ServingBundle

TOP_EXPLANATION_FEATURES = 8
MIN_ALTERNATIVE_PROBABILITY = 0.05
MAX_ALTERNATIVES = 3


def build_prediction(row: pd.Series, inputs: dict[str, float], bundle: ServingBundle,
                     model_version: str | None) -> dict[str, Any]:
    """Build a :class:`PredictionResponse` payload from one model-output row."""
    role = str(row["predicted_role"])
    probabilities = sorted(
        ({"role": r, "label": bundle.role_label(r), "probability": float(row[f"prob__{r}"])}
         for r in bundle.meta["classes"]),
        key=lambda p: p["probability"], reverse=True)
    alternatives = [p for p in probabilities[1:]
                    if p["probability"] >= MIN_ALTERNATIVE_PROBABILITY][:MAX_ALTERNATIVES]

    medians = bundle.role_profiles.get(role, {}).get("features", {})
    catalog = bundle.catalog
    contributions = sorted(
        ((f, float(row[f"contrib__{f}"])) for f in bundle.features),
        key=lambda item: abs(item[1]), reverse=True)[:TOP_EXPLANATION_FEATURES]
    explanation = [{
        "feature": f,
        "label": catalog[f]["label"],
        "group": catalog[f]["group"],
        "value": float(inputs[f]),
        "contribution": round(c, 6),
        "direction": "supports" if c >= 0 else "opposes",
        "role_median": medians.get(f, {}).get("median"),
        "description": catalog[f]["description"],
    } for f, c in contributions]

    info = bundle.roles.get(role, {})
    return {
        "predicted_role": role,
        "role_label": info.get("label", role),
        "role_description": info.get("description", ""),
        "confidence": float(row["confidence"]),
        "alternatives": alternatives,
        "probabilities": probabilities,
        "explanation": explanation,
        "explanation_method": str(row.get("explanation_method", "unknown")),
        "model_version": model_version,
    }
