"""Offline RL for question selection, learned from logged interview steps (steps.csv from run_interviews).

Each episode is a sequence of (state, action). A question costs c_question; "stop" ends the episode with
the outcome of the final category: correct (+1), wrong (-c_wrong) or severe (-c_severe; a statin for a
contraindicated patient, or a missed care gap). Best trained on the exploratory
`--policy random --repeats R` run.

Two methods:

  expected        fitted Q iteration on the expected return, Q(s,a) <- r + max_a' Q(s',a'), one ridge model
                  per action, plus a separate logistic "may I stop?" barrier on P(severe | stop).

  distributional  (default) distributional fitted Q iteration with a probabilistic barrier (PCBF):
                  for every (s, a) a categorical model gives the distribution of the episode's outcome,
                  P(correct, wrong, severe | s, a), and a ridge model gives the expected number of further
                  questions N(s, a). The distributional Bellman backup is
                      stop:      Z(s, stop) = the logged outcome (one-hot)
                      question:  Z(s, a)    = Z(s', a*),   N(s, a) = 1 + N(s', a*)
                  where a* is the safe greedy action at s': among actions with P(severe) <= eps_severe, the
                  one with the highest E[R] - c_question * N; if none is safe, the one with the lowest
                  P(severe). The same rule picks actions when the policy runs, so the barrier constrains
                  every step, not only the decision to stop.

Two safety options (distributional only), both stored in the model so the policy runs as it was trained:
  require_before_stop   hard action constraint: "stop" is not allowed until these topics were asked
                        (e.g. side_effects, found by the interview error map: the learned policy's severe
                        errors are stops before the relevant question). Applied in the Bellman backup
                        (a* is chosen among allowed actions) and when the policy runs.
  reward_severe         reward of a severe outcome used for the values (default c_severe). The logged
                        outcomes are still classified with c_severe, the cost they were logged with.

  python -m mimic.conversation.offline_q --steps results_mimic/demo/interviews/<run>/steps.csv
  -> q_model.json next to steps.csv; run it with: run_interviews --policy fqi --q-model <path>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .policy import ACTIONS, CONFIRM, ORDER, state_features

META = {"sid", "repeat", "t", "action", "episode_reward", "correct_after"}


def _state_cols(df):
    return [c for c in df.columns if c not in META]


def _stop_ok(asked: set, required) -> bool:
    return all(t in asked for t in required)


def _allowed(row, required=()):
    todo = [t for t in ORDER if not row[f"asked_{t}"]]
    a = todo + (["stop"] if not todo or _stop_ok({t for t in ORDER if row[f"asked_{t}"]}, required) else [])
    if row.get("confirmable", 0) > 0:          # only in logs recorded with the confirm action
        a.append(CONFIRM)
    return a


def _actions(df):
    return ACTIONS + ([CONFIRM] if "confirmable" in df.columns else [])


def _xb(X):
    return np.hstack([X, np.ones((len(X), 1))])


def _ridge(X, y, l2=1.0):
    Xb = _xb(X)
    reg = l2 * np.eye(Xb.shape[1]); reg[-1, -1] = 0
    return np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)


def _softmax(Z):
    Z = Z - Z.max(1, keepdims=True); P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def _fit_softmax(X, Y, B=None, l2=1.0, iters=300, lr=0.2):
    """Multinomial logistic regression on soft targets Y (n x K); warm start from B."""
    Xb = _xb(X)
    B = np.zeros((Xb.shape[1], Y.shape[1])) if B is None else B.copy()
    reg = np.ones((Xb.shape[1], 1)); reg[-1] = 0
    for _ in range(iters):
        B -= lr * (Xb.T @ (_softmax(Xb @ B) - Y) / len(X) + l2 * reg * B / len(X))
    return B


def _logistic(X, y, l2=1.0, iters=800, lr=0.1):
    Xb = _xb(X); b = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ b))
        b -= lr * (Xb.T @ (p - y) / len(X) + l2 * np.r_[b[:-1], 0] / len(X))
    return b


def safe_greedy(P: dict, N: dict, R: np.ndarray, c_question: float, eps: float):
    """Pick an action from {a: P(correct, wrong, severe)} and {a: expected further questions}."""
    value = {a: float(P[a] @ R - c_question * N[a]) for a in P}
    safe = [a for a in P if P[a][2] <= eps]
    if safe:
        return max(safe, key=value.get)
    return min(P, key=lambda a: P[a][2])


def _prepare(steps, c_question, required=()):
    df = steps.sort_values(["sid", "repeat", "t"]).reset_index(drop=True)
    cols = _state_cols(df)
    X = df[cols].to_numpy(float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    n_q = df.groupby(["sid", "repeat"])["action"].transform(lambda a: (a != "stop").sum())
    outcome = (df["episode_reward"] + c_question * n_q).to_numpy()          # +1 / -c_wrong / -c_severe
    is_stop = (df["action"] == "stop").to_numpy()
    ep = df[["sid", "repeat"]].astype(str).agg("|".join, axis=1).to_numpy()
    nxt = np.r_[np.arange(1, len(df)), -1]
    nxt = np.where(np.r_[ep[1:] == ep[:-1], False] & ~is_stop, nxt, -1)
    allowed_next = [(_allowed(df.iloc[j], required) if j >= 0 else []) for j in nxt]
    return df, cols, (X - mu) / sd, mu, sd, outcome, is_stop, nxt, allowed_next


def fit_expected(steps, c_question=0.05, c_severe=20.0, iters=10, l2=1.0) -> dict:
    df, cols, Xs, mu, sd, outcome, is_stop, nxt, allowed_next = _prepare(steps, c_question)
    r = np.where(is_stop, outcome, -c_question)
    ACTS = _actions(df)
    W = {a: np.zeros(Xs.shape[1] + 1) for a in ACTS}
    for _ in range(iters):
        Q = {a: _xb(Xs) @ W[a] for a in ACTS}
        target = r.astype(float).copy()
        for i, j in enumerate(nxt):
            if j >= 0:
                target[i] += max(Q[a][j] for a in allowed_next[i])
        for a in ACTS:
            m = (df["action"] == a).to_numpy()
            if m.sum() >= 2:
                W[a] = _ridge(Xs[m], target[m], l2)
    sev = (outcome <= -c_severe + 1e-9).astype(float)[is_stop]
    B = _logistic(Xs[is_stop], sev, l2) if is_stop.sum() >= 2 and sev.any() else None
    return {"kind": "expected", "cols": cols, "mu": mu.tolist(), "sd": sd.tolist(),
            "actions": ACTS, "W": {a: w.tolist() for a, w in W.items()}, "barrier": None if B is None else B.tolist(),
            "n_steps": int(len(df)), "n_episodes": int(len(set(zip(df.sid, df.repeat))))}


def fit_distributional(steps, c_question=0.05, c_wrong=5.0, c_severe=20.0, eps_severe=0.05,
                       iters=10, l2=1.0, require_before_stop=(), reward_severe=None) -> dict:
    required = list(require_before_stop)
    df, cols, Xs, mu, sd, outcome, is_stop, nxt, allowed_next = _prepare(steps, c_question, required)
    R = np.array([1.0, -c_wrong, -(c_severe if reward_severe is None else reward_severe)])
    cls = np.where(outcome >= 1 - 1e-9, 0, np.where(outcome <= -c_severe + 1e-9, 2, 1))
    onehot = np.eye(3)[cls]
    acts = df["action"].to_numpy()
    ACTS = _actions(df)
    d = Xs.shape[1] + 1
    Bp = {a: np.zeros((d, 3)) for a in ACTS}                  # outcome distribution per action
    Wn = {a: np.zeros(d) for a in ACTS}                        # expected further questions per action
    for _ in range(iters):
        P = {a: _softmax(_xb(Xs) @ Bp[a]) for a in ACTS}
        Nq = {a: (np.zeros(len(df)) if a == "stop" else np.maximum(_xb(Xs) @ Wn[a], 1.0)) for a in ACTS}
        tp, tn = onehot.copy(), np.zeros(len(df))
        for i, j in enumerate(nxt):
            if j >= 0:
                a_star = safe_greedy({a: P[a][j] for a in allowed_next[i]},
                                     {a: Nq[a][j] for a in allowed_next[i]}, R, c_question, eps_severe)
                tp[i], tn[i] = P[a_star][j], 1.0 + Nq[a_star][j]
        for a in ACTS:
            m = acts == a
            if m.sum() >= 2:
                Bp[a] = _fit_softmax(Xs[m], tp[m], Bp[a], l2)
                if a != "stop":
                    Wn[a] = _ridge(Xs[m], tn[m], l2)
    return {"kind": "distributional", "cols": cols, "mu": mu.tolist(), "sd": sd.tolist(),
            "actions": ACTS, "Bp": {a: b.tolist() for a, b in Bp.items()}, "Wn": {a: w.tolist() for a, w in Wn.items()},
            "R": R.tolist(), "c_question": c_question, "eps_severe": eps_severe, "require_before_stop": required,
            "n_steps": int(len(df)), "n_episodes": int(len(set(zip(df.sid, df.repeat))))}


def fit(steps, c_question=0.05, c_severe=20.0, iters=10, l2=1.0, method="distributional", **kw) -> dict:
    if method == "expected":
        return fit_expected(steps, c_question, c_severe, iters, l2)
    return fit_distributional(steps, c_question, c_severe=c_severe, iters=iters, l2=l2, **kw)


class LearnedPolicy:
    """Runs a q_model.json from either method."""

    def __init__(self, path, eps_severe=None):
        m = json.loads(Path(path).read_text())
        self.m, self.kind = m, m.get("kind", "expected")
        self.name = "dfqi_pcbf" if self.kind == "distributional" else "fqi"
        self.cols, self.mu, self.sd = m["cols"], np.array(m["mu"]), np.array(m["sd"])
        self.eps = eps_severe if eps_severe is not None else m.get("eps_severe", 0.05)

    def _x(self, facts, asked, n_q, conf=None):
        s = state_features(facts, asked, n_q, conf if "confirmable" in self.cols else None)
        return _xb(((np.array([s[c] for c in self.cols], float) - self.mu) / self.sd)[None, :])

    def _allowed(self, asked, conf):
        todo = [t for t in ORDER if t not in asked]
        allowed = todo + (["stop"] if not todo or _stop_ok(set(asked), self.m.get("require_before_stop", ())) else [])
        if conf is not None and conf["topic"] is not None and CONFIRM in self.m.get("actions", ACTIONS):
            allowed.append(CONFIRM)
        return allowed

    def distribution(self, facts, asked, n_q, conf=None):
        """{action: (P(correct, wrong, severe), expected further questions)} for the allowed actions."""
        x, m = self._x(facts, asked, n_q, conf), self.m
        allowed = self._allowed(asked, conf)
        return {a: (_softmax(x @ np.array(m["Bp"][a]))[0],
                    0.0 if a == "stop" else max(float((x @ np.array(m["Wn"][a]))[0]), 1.0)) for a in allowed}

    def act(self, facts, asked, n_q, rng, conf=None):
        if self.kind == "distributional":
            dist = self.distribution(facts, asked, n_q, conf)
            return safe_greedy({a: p for a, (p, _) in dist.items()}, {a: n for a, (_, n) in dist.items()},
                               np.array(self.m["R"]), self.m["c_question"], self.eps)
        x, m = self._x(facts, asked, n_q, conf), self.m
        allowed = self._allowed(asked, conf)
        q = {a: float((x @ np.array(m["W"][a]))[0]) for a in allowed}
        best = max(q, key=q.get)
        if best == "stop" and m.get("barrier") is not None and len(allowed) > 1:
            if 1 / (1 + np.exp(-float((x @ np.array(m["barrier"]))[0]))) > self.eps:
                q.pop("stop"); best = max(q, key=q.get)
        return best


def policy_view(steps, model_path: Path) -> list:
    """What the learned interview policy saw at each logged step: for every allowed action the predicted
    P(correct, wrong, severe) and the value E[R] - c_question * N used by the safe greedy rule.
    Recomputed from the saved q-model and the logged state; must reproduce the logged action."""
    m = json.loads(model_path.read_text())
    mu, sd, R = np.array(m["mu"]), np.array(m["sd"]), np.array(m["R"])
    out = []
    for st in steps:
        s = st["state"]
        x = np.r_[(np.array([s[c] for c in m["cols"]], float) - mu) / sd, 1.0]
        allowed = _allowed(s, m.get("require_before_stop", ()))
        P = {a: _softmax((x @ np.array(m["Bp"][a]))[None, :])[0] for a in allowed}
        N = {a: 0.0 if a == "stop" else max(float(x @ np.array(m["Wn"][a])), 1.0) for a in allowed}
        chosen = safe_greedy(P, N, R, m["c_question"], m["eps_severe"])
        if chosen != st["action"]:
            raise ValueError(f"{model_path}: recomputed action {chosen} != logged {st['action']}")
        out.append({"chosen": chosen, "eps": m["eps_severe"],
                    "options": [{"a": a, "p": [round(float(v), 4) for v in P[a]],
                                 "v": round(float(P[a] @ R - m["c_question"] * N[a]), 3)} for a in allowed]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", required=True)
    ap.add_argument("--method", choices=["distributional", "expected"], default="distributional")
    ap.add_argument("--c-question", type=float, default=0.05)
    ap.add_argument("--eps-severe", type=float, default=0.05, help="distributional: barrier on P(severe)")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--folds", type=int, default=0,
                    help="with --fold k: train only on patients outside fold k (test on fold k)")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--drop-features", default="",
                    help="comma-separated state features to leave out (ablation), e.g. relevant_left")
    ap.add_argument("--max-repeat", type=int,
                    help="use only the first R random episodes per scenario (data-size ablation)")
    ap.add_argument("--out")
    a = ap.parse_args()
    steps = pd.read_csv(a.steps)
    drop = [c for c in a.drop_features.split(",") if c]
    missing = [c for c in drop if c not in steps.columns]
    if missing:
        raise SystemExit(f"unknown features: {missing}")
    steps = steps.drop(columns=drop)
    if a.max_repeat:
        steps = steps[steps["repeat"] < a.max_repeat]
    if a.folds:
        from .scenarios import fold_of
        steps = steps[[fold_of(x, a.folds) != a.fold for x in steps["sid"]]]
    kw = {"eps_severe": a.eps_severe} if a.method == "distributional" else {}
    m = fit(steps, a.c_question, iters=a.iters, method=a.method, **kw)
    out = Path(a.out) if a.out else Path(a.steps).with_name(
        "q_model.json" if a.method == "distributional" else "q_model_expected.json")
    out.write_text(json.dumps(m))
    print(f"Fitted {a.method} Q on {m['n_steps']} steps from {m['n_episodes']} episodes"
          f"{' without ' + ','.join(drop) if drop else ''} -> {out}")


if __name__ == "__main__":
    main()
