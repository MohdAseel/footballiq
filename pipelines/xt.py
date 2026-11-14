"""Expected threat (xT): value of having the ball in each zone of the pitch.

The grid is learned by value iteration from label-free event counts (Karun Singh's xT model)::

    xT[c] = P(shot | c) * P(goal | shot, c) + P(move | c) * sum_d T[c, d] * xT[d]

where ``T[c, d]`` is the probability that a move attempted from cell ``c`` ends successfully in
cell ``d`` (failed moves end with zero value). No role labels are used, so learning the grid on
all matches does not leak target information into the role classifier.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pipelines.event_stats import XT_CELLS, XT_NX, XT_NY

DEFAULT_ITERATIONS = 50


def empty_counts() -> dict[str, np.ndarray]:
    """Zeroed accumulator with the same keys as :func:`pipelines.event_stats.xt_counts`."""
    return {"shots": np.zeros(XT_CELLS), "goals": np.zeros(XT_CELLS),
            "moves": np.zeros(XT_CELLS), "transitions": np.zeros((XT_CELLS, XT_CELLS))}


def add_counts(total: dict[str, np.ndarray], part: dict[str, np.ndarray]) -> None:
    """Add ``part`` into ``total`` in place."""
    for key, value in part.items():
        total[key] += value


def learn_grid(counts: dict[str, np.ndarray],
               iterations: int = DEFAULT_ITERATIONS) -> np.ndarray:
    """Return the xT value of every cell (length 96, index = ``x_cell * 8 + y_cell``)."""
    shots, goals = counts["shots"], counts["goals"]
    moves, transitions = counts["moves"], counts["transitions"]
    actions = shots + moves
    with np.errstate(divide="ignore", invalid="ignore"):
        p_shot = np.where(actions > 0, shots / actions, 0.0)
        p_move = np.where(actions > 0, moves / actions, 0.0)
        p_goal = np.where(shots > 0, goals / shots, 0.0)
        move_to = np.where(moves[:, None] > 0, transitions / moves[:, None], 0.0)
    xt = np.zeros(XT_CELLS)
    for _ in range(iterations):
        xt = p_shot * p_goal + p_move * (move_to @ xt)
    return xt


def grid_payload(xt: np.ndarray) -> dict[str, Any]:
    """JSON-friendly description of the grid (row = x band from own goal, column = y band)."""
    return {"nx": XT_NX, "ny": XT_NY, "cell_yards": 10,
            "values": xt.reshape(XT_NX, XT_NY).round(6).tolist()}


def grid_from_payload(payload: dict[str, Any]) -> np.ndarray:
    """Inverse of :func:`grid_payload`: flat array of 96 cell values."""
    return np.asarray(payload["values"], dtype=float).reshape(-1)
