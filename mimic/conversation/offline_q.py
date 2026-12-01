"""Offline RL for question selection: fitted Q iteration on logged interview steps, plus a stop barrier.

Input: steps.csv from run_interviews (best from the exploratory `--policy random --repeats R` run).
Each episode is a sequence of (state, action); question actions cost c_question, and "stop" ends the
episode with the outcome reward (+1 correct, -c_wrong, -c_severe), recovered from the logged episode reward.

  Q(s, a) <- r(s, a) + max_{a' allowed in s'} Q(s', a')         (iterated; one ridge model per action)

Barrier (PCBF-style, one-step): a logistic model of P(severe | stop in state s) fitted on the logged stop
steps. The learned policy may stop only if that probability is <= eps_severe (or nothing is left to ask).

  python -m mimic.conversation.offline_q --steps results_mimic/demo/interviews/<run>/steps.csv
  -> q_model.json next to steps.csv; use it with: run_interviews --policy fqi --q-model <path>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .policy import ACTIONS, ORDER, state_features


def _state_cols(df):
    skip = {"sid", "repeat", "t", "action", "episode_reward", "correct_after"}
    return [c for c in df.columns if c not in skip]


def _allowed(row_or_dict):
    left = [t for t in ORDER if not row_or_dict[f"asked_{t}"]]
    return left + ["stop"]


def _ridge(X, y, l2=1.0):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    reg = l2 * np.eye(Xb.shape[1]); reg[-1, -1] = 0
    return np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)


def _pred(X, w):
    return np.hstack([X, np.ones((len(X), 1))]) @ w


def _logistic(X, y, l2=1.0, iters=800, lr=0.1):
    Xb = np.hstack([X, np.ones((len(X), 1))]); b = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ b))
        b -= lr * (Xb.T @ (p - y) / len(X) + l2 * np.r_[b[:-1], 0] / len(X))
    return b


def fit(steps: pd.DataFrame, c_question=0.05, c_severe=20.0, iters=10, l2=1.0) -> dict:
    df = steps.sort_values(["sid", "repeat", "t"]).reset_index(drop=True)
    cols = _state_cols(df)
    X = df[cols].to_numpy(float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    n_q = df.groupby(["sid", "repeat"])["action"].transform(lambda a: (a != "stop").sum())
    outcome = df["episode_reward"] + c_question * n_q                      # +1 / -c_wrong / -c_severe
    is_stop = (df["action"] == "stop").to_numpy()
    r = np.where(is_stop, outcome, -c_question)
    nxt = np.r_[np.arange(1, len(df)), -1]
    same_ep = np.r_[(df[["sid", "repeat"]].iloc[1:].to_numpy() == df[["sid", "repeat"]].iloc[:-1].to_numpy()).all(1), False]
    nxt = np.where(same_ep & ~is_stop, nxt, -1)
    allowed_next = [(_allowed(df.iloc[j]) if j >= 0 else []) for j in nxt]
    W = {a: np.zeros(Xs.shape[1] + 1) for a in ACTIONS}
    for _ in range(iters):
        Q = {a: _pred(Xs, W[a]) for a in ACTIONS}
        target = r.astype(float).copy()
        for i, j in enumerate(nxt):
            if j >= 0:
                target[i] += max(Q[a][j] for a in allowed_next[i])
        for a in ACTIONS:
            m = (df["action"] == a).to_numpy()
            if m.sum() >= 2:
                W[a] = _ridge(Xs[m], target[m], l2)
    stop_rows = is_stop
    sev = (outcome <= -c_severe + 1e-9).to_numpy(float)[stop_rows]
    B = _logistic(Xs[stop_rows], sev, l2) if stop_rows.sum() >= 2 and sev.any() else None
    return {"cols": cols, "mu": mu.tolist(), "sd": sd.tolist(), "W": {a: w.tolist() for a, w in W.items()},
            "barrier": None if B is None else B.tolist(), "n_steps": int(len(df)),
            "n_episodes": int(df.groupby(["sid", "repeat"]).ngroups)}


class LearnedPolicy:
    name = "fqi"

    def __init__(self, path, eps_severe=0.05):
        m = json.loads(Path(path).read_text())
        self.cols, self.mu, self.sd = m["cols"], np.array(m["mu"]), np.array(m["sd"])
        self.W = {a: np.array(w) for a, w in m["W"].items()}
        self.B = None if m.get("barrier") is None else np.array(m["barrier"])
        self.eps = eps_severe

    def act(self, facts, asked, n_q, rng):
        s = state_features(facts, asked, n_q)
        x = ((np.array([s[c] for c in self.cols], float) - self.mu) / self.sd)[None, :]
        allowed = [t for t in ORDER if t not in asked] + ["stop"]
        q = {a: float(_pred(x, self.W[a])[0]) for a in allowed}
        best = max(q, key=q.get)
        if best == "stop" and self.B is not None and len(allowed) > 1:
            p_sev = 1 / (1 + np.exp(-float(_pred(x, self.B)[0])))
            if p_sev > self.eps:                     # barrier: not safe to stop yet
                q.pop("stop"); best = max(q, key=q.get)
        return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", required=True)
    ap.add_argument("--c-question", type=float, default=0.05)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()
    steps = pd.read_csv(a.steps)
    m = fit(steps, a.c_question, iters=a.iters)
    out = Path(a.out) if a.out else Path(a.steps).with_name("q_model.json")
    out.write_text(json.dumps(m))
    print(f"Fitted Q on {m['n_steps']} steps from {m['n_episodes']} episodes "
          f"({'with' if m['barrier'] else 'without'} stop barrier) -> {out}")


if __name__ == "__main__":
    main()
