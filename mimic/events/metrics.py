"""Scores for predicted event-time distributions (on rows with a known outcome)."""
from __future__ import annotations

import numpy as np


def brier(risk: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((risk - y) ** 2))


def crps_samples(samples: np.ndarray, y: np.ndarray, max_pairs: int = 100) -> float:
    """Mean CRPS of sample forecasts (N, S) against outcomes y (N,)."""
    s = samples[:, :max_pairs]
    term1 = np.abs(s - y[:, None]).mean(1)
    term2 = np.abs(s[:, :, None] - s[:, None, :]).mean((1, 2))
    return float(np.mean(term1 - 0.5 * term2))


def c_index(score: np.ndarray, time: np.ndarray, event: np.ndarray, max_n: int = 3000, seed: int = 0) -> float:
    """Harrell's C: higher score should mean an earlier event. event: 1/0."""
    n = len(score)
    if n > max_n:
        idx = np.random.default_rng(seed).choice(n, max_n, replace=False)
        score, time, event = score[idx], time[idx], event[idx]
    ti, tj = time[:, None], time[None, :]
    comparable = (ti < tj) & (event[:, None] == 1)
    if not comparable.any():
        return float("nan")
    si, sj = score[:, None], score[None, :]
    conc = ((si > sj) + 0.5 * (si == sj)) * comparable
    return float(conc.sum() / comparable.sum())


def calibration(risk: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """Expected calibration error over risk deciles, and observed / predicted overall."""
    order = np.argsort(risk)
    groups = np.array_split(order, bins)
    ece = sum(len(g) * abs(risk[g].mean() - y[g].mean()) for g in groups if len(g)) / len(risk)
    return {"ece": float(ece), "obs_over_pred": float(y.mean() / max(risk.mean(), 1e-9))}


def outcome_scores(pred: dict, T: np.ndarray, M: np.ndarray, horizon: float = 1.0) -> dict:
    """Scores against realized outcomes. T, M: realized first-event time and mode
    (mode -1 = no event observed; such rows must have T >= horizon to be scored)."""
    key = f"risk_ascvd_{horizon:g}y"
    y = ((M == 0) & (T <= horizon)).astype(float)
    known = (M >= 0) | (T >= horizon)
    out = {"n_scored": int(known.sum()), "event_rate": float(y[known].mean()) if known.any() else float("nan"),
           "brier": brier(pred[key][known], y[known])}
    out.update(calibration(pred[key][known], y[known]))
    ev = M >= 0
    if ev.sum() > 1:
        out["crps_T"] = crps_samples(pred["T_samples"][ev], T[ev])
    out["c_index_ascvd"] = c_index(pred[key], np.where(M >= 0, T, np.inf), (M == 0).astype(int))
    return out
