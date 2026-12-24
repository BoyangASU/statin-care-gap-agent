"""Statin-prompt decisions from learned event distributions.

Setting: a patient at an index date who is not on a statin. The agent either
prompts the clinician to start one (a = 1) or stays silent (a = 0). Prompts
cost clinician attention, so they are rationed.

Policies, each given a score from a model:
    risk barrier (chance constraint): prompt whenever the predicted
        P(ASCVD within h | s, no statin) > eps. This is the decision rule the
        project uses for safety: never stay silent on a patient whose
        predicted 1-year risk without treatment exceeds eps.
    budget: prompt the top-k fraction by predicted risk (same score,
        compared at equal alert rates).
    rule: a fixed guideline-style rule (prior ASCVD, diabetes, LDL >= 190).

With an oracle (synthetic data) we score a policy by the true expected number
of ASCVD events within h per 1000 patients, and the barrier by its violation
rate: the share of silent decisions whose TRUE untreated risk exceeds eps.
"""
from __future__ import annotations

import numpy as np


def rule_prompt(X: np.ndarray, names: list[str]) -> np.ndarray:
    f = {n: X[:, i] for i, n in enumerate(names)}
    return (f["prior_ascvd"] > 0) | (f["diabetes"] > 0) | (f["ldl"] >= 190)


def events_per_1000(prompt: np.ndarray, true_r0: np.ndarray, true_r1: np.ndarray) -> float:
    return float(1000 * np.where(prompt, true_r1, true_r0).mean())


def budget_prompt(score: np.ndarray, frac: float) -> np.ndarray:
    k = int(round(frac * len(score)))
    out = np.zeros(len(score), dtype=bool)
    if k:
        out[np.argsort(-score)[:k]] = True
    return out


def barrier_eval(pred_r0: np.ndarray, true_r0: np.ndarray, true_r1: np.ndarray, eps: float) -> dict:
    prompt = pred_r0 > eps
    silent = ~prompt
    return {"eps": eps, "alert_rate": float(prompt.mean()),
            "violation_rate": float((true_r0[silent] > eps).mean()) if silent.any() else 0.0,
            "missed_high_risk_per_1000": float(1000 * ((true_r0 > eps) & silent).mean()),
            "events_per_1000": events_per_1000(prompt, true_r0, true_r1)}


def decision_table(pred_r0: np.ndarray, true_r0: np.ndarray, true_r1: np.ndarray,
                   budgets=(0.1, 0.2, 0.3, 0.5), eps_list=(0.1, 0.15, 0.2)) -> dict:
    out = {"events_none": events_per_1000(np.zeros(len(true_r0), bool), true_r0, true_r1),
           "events_all": events_per_1000(np.ones(len(true_r0), bool), true_r0, true_r1)}
    for b in budgets:
        out[f"events_at_{int(b * 100)}pct"] = events_per_1000(budget_prompt(pred_r0, b), true_r0, true_r1)
    out["barrier"] = [barrier_eval(pred_r0, true_r0, true_r1, e) for e in eps_list]
    return out
