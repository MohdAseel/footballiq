"""Stage ``split``: stratified train/test split grouped by player.

The same player can appear in several competition-seasons; grouping by ``player_id`` keeps all
of a player's rows on one side so the test score is not inflated by identity leakage.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from pipelines.common.config import get_paths, load_params
from pipelines.common.io import write_json
from pipelines.common.logging_utils import get_logger
from pipelines.common.stage import stage_run

logger = get_logger(__name__)


class LeakageError(RuntimeError):
    """Raised if a player ends up in both train and test sets."""


def group_split(
    df: pd.DataFrame, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``df`` into train/test, stratified by role and grouped by player id."""
    n_splits = max(2, round(1 / test_size))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, df["role"], groups=df["player_id"]))
    train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
    overlap = set(train["player_id"]) & set(test["player_id"])
    if overlap:
        raise LeakageError(f"{len(overlap)} players in both splits")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def split_report(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Sizes and class balance of both splits."""
    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "test_fraction": round(len(test) / (len(train) + len(test)), 4),
        "train_players": int(train["player_id"].nunique()),
        "test_players": int(test["player_id"].nunique()),
        "player_overlap": 0,
        "train_class_counts": train["role"].value_counts().sort_index().to_dict(),
        "test_class_counts": test["role"].value_counts().sort_index().to_dict(),
    }


def main() -> None:
    """Entry point: ``python -m pipelines.split``."""
    paths, params = get_paths(), load_params()
    with stage_run("split") as stage:
        df = pd.read_parquet(paths.processed / "player_features.parquet")
        train, test = group_split(df, float(params["split"]["test_size"]), int(params["seed"]))
        train.to_parquet(paths.processed / "train.parquet", index=False)
        test.to_parquet(paths.processed / "test.parquet", index=False)
        report = split_report(train, test)
        write_json(paths.reports / "split.json", report)
        stage.log_metric("train_rows", report["train_rows"])
        stage.log_metric("test_rows", report["test_rows"])
        logger.info("Split: %d train / %d test rows", len(train), len(test))


if __name__ == "__main__":
    main()
