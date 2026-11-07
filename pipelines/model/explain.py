"""Per-prediction explanations: how strongly each feature supports the predicted role.

Two methods, chosen by classifier type:

* ``linear`` (logistic regression): exact log-odds contribution
  ``coefficient[class] * standardised_value``. The scaler centres features on the training
  mean, so a contribution of 0 means "average player".
* ``occlusion`` (tree ensembles): drop in the predicted-class probability when one feature is
  replaced by its training mean. One batched ``predict_proba`` call per request keeps latency
  low, unlike exact TreeSHAP on large forests (SHAP is still used for the global summary).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


class ContributionExplainer:
    """Explain predictions of a fitted ``Pipeline(scaler, classifier)``."""

    def __init__(self, pipeline: Pipeline, reference: np.ndarray) -> None:
        """Create the explainer.

        Args:
            pipeline: fitted scikit-learn pipeline whose last step is the classifier.
            reference: per-feature training means (raw feature space) used for occlusion.
        """
        self.pipeline = pipeline
        self.reference = np.asarray(reference, dtype=float)
        self.method = "linear" if isinstance(pipeline[-1], LogisticRegression) else "occlusion"

    def contributions(self, X: np.ndarray, class_idx: np.ndarray) -> np.ndarray:
        """Return an ``(n_rows, n_features)`` matrix of contributions to ``class_idx``."""
        X = np.asarray(X, dtype=float)
        class_idx = np.asarray(class_idx, dtype=int)
        if self.method == "linear":
            scaled = self.pipeline[:-1].transform(X)
            coef = self.pipeline[-1].coef_
            return scaled * coef[class_idx]
        return self._occlusion(X, class_idx)

    def _occlusion(self, X: np.ndarray, class_idx: np.ndarray) -> np.ndarray:
        """Probability drop when each feature in turn is set to its reference value."""
        n_rows, n_features = X.shape
        rows = np.arange(n_rows)
        base = self.pipeline.predict_proba(X)[rows, class_idx]
        stacked = np.repeat(X[:, None, :], n_features, axis=1)
        diag = np.arange(n_features)
        stacked[:, diag, diag] = self.reference[diag]
        probs = self.pipeline.predict_proba(stacked.reshape(n_rows * n_features, n_features))
        probs = probs.reshape(n_rows, n_features, -1)
        occluded = probs[rows[:, None], diag[None, :], class_idx[:, None]]
        return base[:, None] - occluded
