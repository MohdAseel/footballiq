"""Stage ``eda``: exploratory plots and summary statistics of the feature table.

Outputs ``reports/eda/`` (PNG plots) and ``reports/eda_summary.json``; the plots are also
attached to the stage's MLflow run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless rendering inside containers
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from pipelines.common.config import get_paths  # noqa: E402
from pipelines.common.io import write_json  # noqa: E402
from pipelines.common.logging_utils import get_logger  # noqa: E402
from pipelines.common.stage import stage_run  # noqa: E402
from pipelines.features import ALL_FEATURES  # noqa: E402

logger = get_logger(__name__)

KEY_FEATURES = ["avg_x", "avg_width", "npxg_p90", "tackles_p90", "crosses_p90",
                "passes_att_p90", "dribbles_att_p90", "clearances_p90"]


def plot_class_distribution(df: pd.DataFrame, out: Path) -> None:
    """Bar chart of samples per role."""
    counts = df["role"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts.index, counts.values, color="#2E6F9E")
    ax.set_title("Player-seasons per role")
    ax.set_ylabel("count")
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_feature_boxplots(df: pd.DataFrame, out: Path) -> None:
    """Box plots of key features grouped by role."""
    roles = sorted(df["role"].unique())
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, feature in zip(axes.ravel(), KEY_FEATURES, strict=False):
        ax.boxplot([df.loc[df["role"] == r, feature] for r in roles], showfliers=False)
        ax.set_xticks(range(1, len(roles) + 1), roles)
        ax.set_title(feature)
    fig.suptitle("Key features by role")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_correlation(df: pd.DataFrame, out: Path) -> None:
    """Heatmap of feature correlations."""
    corr = df[ALL_FEATURES].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ALL_FEATURES)), ALL_FEATURES, rotation=90, fontsize=7)
    ax.set_yticks(range(len(ALL_FEATURES)), ALL_FEATURES, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Feature correlation")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_pca(df: pd.DataFrame, out: Path, seed: int) -> float:
    """2-D PCA scatter coloured by role; returns the explained variance of the 2 components."""
    scaled = StandardScaler().fit_transform(df[ALL_FEATURES])
    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(scaled)
    fig, ax = plt.subplots(figsize=(8, 6))
    for role in sorted(df["role"].unique()):
        mask = (df["role"] == role).to_numpy()
        ax.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=0.6, label=role)
    ax.legend(markerscale=2)
    ax.set_title("PCA of player features by role")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return float(pca.explained_variance_ratio_.sum())


def summarise(df: pd.DataFrame) -> dict[str, Any]:
    """Summary statistics written to ``reports/eda_summary.json``."""
    describe = df[ALL_FEATURES].describe().T[["mean", "std", "min", "max"]].round(4)
    return {
        "rows": len(df),
        "features": len(ALL_FEATURES),
        "missing_values": int(df[ALL_FEATURES].isna().sum().sum()),
        "class_counts": df["role"].value_counts().sort_index().to_dict(),
        "competition_counts": df["competition_name"].value_counts().to_dict(),
        "minutes_median": float(df["minutes"].median()),
        "feature_stats": describe.to_dict(orient="index"),
        "role_means": df.groupby("role")[KEY_FEATURES].mean().round(3).to_dict(orient="index"),
    }


def main() -> None:
    """Entry point: ``python -m pipelines.eda``."""
    paths = get_paths()
    from pipelines.common.config import load_params

    seed = int(load_params()["seed"])
    with stage_run("eda") as stage:
        df = pd.read_parquet(paths.processed / "player_features.parquet")
        out_dir = paths.reports / "eda"
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_class_distribution(df, out_dir / "class_distribution.png")
        plot_feature_boxplots(df, out_dir / "feature_boxplots.png")
        plot_correlation(df, out_dir / "correlation.png")
        variance = plot_pca(df, out_dir / "pca_by_role.png", seed)
        summary = summarise(df)
        summary["pca_2d_explained_variance"] = round(variance, 4)
        write_json(paths.reports / "eda_summary.json", summary)
        stage.log_metric("rows", summary["rows"])
        stage.log_metric("pca_2d_explained_variance", variance)
        stage.log_metric("class_imbalance_ratio",
                         float(np.max(list(summary["class_counts"].values()))
                               / np.min(list(summary["class_counts"].values()))))
        stage.add_artifact(out_dir)
        logger.info("EDA written to %s", out_dir)


if __name__ == "__main__":
    main()
