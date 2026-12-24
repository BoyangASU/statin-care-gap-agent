"""Deferral policies on an offline dataset: risk-coverage curves and one-step policy outcomes.

Each method gives every patient a defer score (higher = defer first). Sweeping a threshold over the
score traces a risk-coverage curve: coverage = share automated, risk = error rate among automated.
Learned methods are scored out of fold (patient-level cross-validation), never on their training rows.

    fixed_rule       today's pipeline: defer if agreement < tau or the majority failed the verifier
    rule_material    fixed_rule, but a verifier failure counts only if fixing it could change the category
    agreement        1 - agreement (self-consistency alone)
    verifier_only    verifier failure, then agreement as a tie-break
    logistic         cost-weighted logistic regression on all features (numpy)
    gbm              cost-weighted gradient boosting (needs scikit-learn; skipped if missing)
    dist_critic      distributional critic: P(correct, wrong, severe | state) by softmax regression;
                     defer score = -E[r_accept]
    dist_pcbf        dist_critic plus a probabilistic barrier: accept only if P(severe | state) <= delta,
                     delta set on the training folds so the severe rate among accepted patients <= eps_severe
    oracle           defers exactly the wrong answers first (upper bound)

The second table evaluates threshold-free policies as they would be deployed: the fixed rules, the
critic (accept iff E[r_accept] > r_defer) and critic + barrier, with mean reward and a Wilson 95% upper
bound on P(severe | accepted).

Usage:  python -m mimic.offline.baselines --labels-dir results_mimic/demo --run qwen_k3_v4 [--eps 0.05]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import FEATURES, build
from mimic.datasets import default_labels_dir

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 2 renamed trapz


# ---------------------------------------------------------------- models ---------------------------
def _folds(n, folds, seed):
    idx = np.random.default_rng(seed).permutation(n)
    for f in range(folds):
        test = idx[f::folds]
        yield np.setdiff1d(idx, test), test


def _std(X, train):
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-9
    return (X - mu) / sd


def fit_logistic(X, y, w, l2=1.0, iters=500, lr=0.1):
    """Weighted L2 logistic regression by gradient descent; X already standardised."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    beta = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ beta))
        g = Xb.T @ (w * (p - y)) / w.sum() + l2 * np.r_[beta[:-1], 0] / len(X)
        beta -= lr * g
    return beta


def fit_softmax(X, Y, l2=1.0, iters=800, lr=0.1):
    """Multinomial logistic regression; Y one-hot (n x K); X already standardised."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    B = np.zeros((Xb.shape[1], Y.shape[1]))
    reg = np.ones((Xb.shape[1], 1)); reg[-1] = 0
    for _ in range(iters):
        Z = Xb @ B; Z -= Z.max(1, keepdims=True)
        P = np.exp(Z); P /= P.sum(1, keepdims=True)
        B -= lr * (Xb.T @ (P - Y) / len(X) + l2 * reg * B / len(X))
    return B


def _softmax_predict(X, B):
    Z = np.hstack([X, np.ones((len(X), 1))]) @ B; Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def outcome_classes(df):
    """0 = correct, 1 = wrong (not severe), 2 = severe."""
    return np.where(df["correct"] == 1, 0, np.where(df["severe"] == 1, 2, 1))


def logistic_scores(df, folds=5, seed=0, severe_weight=4.0):
    """Out-of-fold P(wrong) from a cost-weighted logistic regression."""
    X = df[FEATURES].to_numpy(float); y = 1 - df["correct"].to_numpy(float)
    w = 1 + (severe_weight - 1) * df["severe"].to_numpy(float)
    out = np.zeros(len(df))
    for train, test in _folds(len(df), folds, seed):
        Xs = _std(X, train)
        beta = fit_logistic(Xs[train], y[train], w[train])
        out[test] = 1 / (1 + np.exp(-np.hstack([Xs[test], np.ones((len(test), 1))]) @ beta))
    return out


def gbm_scores(df, folds=5, seed=0, severe_weight=4.0):
    """Out-of-fold P(wrong) from gradient boosting, or None without scikit-learn."""
    try:
        from sklearn.ensemble import GradientBoostingClassifier
    except ImportError:
        return None
    X = df[FEATURES].to_numpy(float); y = 1 - df["correct"].to_numpy(int)
    w = 1 + (severe_weight - 1) * df["severe"].to_numpy(float)
    out = np.zeros(len(df))
    for train, test in _folds(len(df), folds, seed):
        if len(set(y[train])) < 2:
            out[test] = y[train].mean(); continue
        m = GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8,
                                       random_state=seed)
        m.fit(X[train], y[train], sample_weight=w[train])
        out[test] = m.predict_proba(X[test])[:, 1]
    return out


def _calibrate_delta(p_severe, severe, eps_severe):
    """Largest delta such that the severe rate among patients with p_severe <= delta stays <= eps_severe."""
    best = -1.0
    for d in np.unique(p_severe):
        acc = p_severe <= d
        if acc.sum() and severe[acc].mean() <= eps_severe:
            best = d
    return best


def critic(df, c_wrong=5.0, c_severe=20.0, eps_severe=0.01, folds=5, seed=0):
    """Out-of-fold outcome distribution, expected accept reward, and barrier pass/fail."""
    X = df[FEATURES].to_numpy(float); cls = outcome_classes(df)
    Y = np.eye(3)[cls]; sev = (cls == 2).astype(float)
    P = np.zeros((len(df), 3)); passes = np.zeros(len(df), bool)
    for train, test in _folds(len(df), folds, seed):
        Xs = _std(X, train)
        B = fit_softmax(Xs[train], Y[train])
        P[test] = _softmax_predict(Xs[test], B)
        # delta from inner out-of-fold predictions on the training part (no test labels used)
        inner = np.zeros(len(train))
        for itr, ite in _folds(len(train), folds, seed + 1):
            Xi = _std(X[train], itr)
            inner[ite] = _softmax_predict(Xi[ite], fit_softmax(Xi[itr], Y[train][itr]))[:, 2]
        delta = _calibrate_delta(inner, sev[train], eps_severe)
        passes[test] = P[test, 2] <= delta
    q_accept = P[:, 0] * 1.0 - P[:, 1] * c_wrong - P[:, 2] * c_severe
    return P, q_accept, passes


# ---------------------------------------------------------------- evaluation -----------------------
def scores(df, tau=0.8, crit=None):
    rule = ((df["agree"] < tau) | (df["majority_verified"] < 1)).astype(float)
    rule_mat = ((df["agree"] < tau) | ((df["majority_verified"] < 1) & (df["maj_immaterial_only"] < 1))).astype(float)
    s = {"fixed_rule": rule + (1 - df["agree"]) * 0.01,
         "rule_material": rule_mat + (1 - df["agree"]) * 0.01,
         "agreement": 1 - df["agree"],
         "verifier_only": (1 - df["majority_verified"]) + (1 - df["agree"]) * 0.01,
         "logistic": logistic_scores(df)}
    g = gbm_scores(df)
    if g is not None:
        s["gbm"] = g
    if crit is not None:
        _, q, passes = crit
        s["dist_critic"] = -q
        s["dist_pcbf"] = -q + 1e3 * (~passes)
    s["oracle"] = 1 - df["correct"] + df["severe"]
    return {k: np.asarray(v, float) for k, v in s.items()}


def risk_coverage(df, score):
    """Accept patients in order of increasing score; one point per coverage level."""
    order = np.argsort(score, kind="stable")
    wrong = 1 - df["correct"].to_numpy()[order]; sev = df["severe"].to_numpy()[order]
    ra = df["r_accept"].to_numpy()[order]; rd = df["r_defer"].to_numpy()[order]
    n = np.arange(1, len(df) + 1)
    reward = (np.cumsum(ra) + (rd.sum() - np.cumsum(rd))) / len(df)
    pts = pd.DataFrame({"coverage": n / len(df), "risk": np.cumsum(wrong) / n,
                        "severe_rate": np.cumsum(sev) / n, "n_auto": n, "mean_reward": reward})
    start = {"coverage": 0.0, "risk": 0.0, "severe_rate": 0.0, "n_auto": 0, "mean_reward": rd.mean()}
    return pd.concat([pd.DataFrame([start]), pts], ignore_index=True)


def wilson_upper(k, n, z=1.96):
    if n == 0:
        return 0.0
    p = k / n
    return float((p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))


def policy_row(df, name, accept):
    accept = np.asarray(accept, bool); a = df[accept]
    reward = np.where(accept, df["r_accept"], df["r_defer"]).mean()
    return {"policy": name, "coverage": accept.mean(), "risk": 1 - a["correct"].mean() if len(a) else 0.0,
            "severe_auto": int(a["severe"].sum()), "severe_rate_ub95": wilson_upper(int(a["severe"].sum()), len(a)),
            "mean_reward": float(reward)}


def summarize(df, eps=0.05, tau=0.8, c_wrong=5.0, c_severe=20.0, eps_severe=0.01):
    crit = critic(df, c_wrong, c_severe, eps_severe)
    rows, curves = [], []
    for name, s in scores(df, tau, crit).items():
        rc = risk_coverage(df, s); rc["method"] = name; curves.append(rc)
        ok = rc[rc["risk"] <= eps]; best = ok.loc[ok["coverage"].idxmax()]
        rows.append({"method": name, "aurc": float(_trapz(rc["risk"], rc["coverage"])),
                     f"coverage_at_risk<={eps}": float(best["coverage"]),
                     "severe_auto_there": int(round(best["severe_rate"] * best["n_auto"])),
                     "best_mean_reward": float(rc["mean_reward"].max())})
    _, q, passes = crit
    r_defer = df["r_defer"].to_numpy()
    verified = df["majority_verified"] == 1
    pol = [policy_row(df, f"fixed_rule (tau={tau})", (df["agree"] >= tau) & verified),
           policy_row(df, "rule_material", (df["agree"] >= tau) & (verified | (df["maj_immaterial_only"] == 1))),
           policy_row(df, "dist_critic (E[r]>r_defer)", q > r_defer),
           policy_row(df, f"dist_pcbf (eps_severe={eps_severe})", (q > r_defer) & passes),
           policy_row(df, "accept_all", np.ones(len(df), bool)),
           policy_row(df, "defer_all", np.zeros(len(df), bool)),
           policy_row(df, "oracle", df["correct"] == 1)]
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True), pd.DataFrame(pol)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default=default_labels_dir())
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int)
    ap.add_argument("--eps", type=float, default=0.05, help="target error rate among automated patients")
    ap.add_argument("--eps-severe", type=float, default=0.01, help="barrier target for P(severe | accepted)")
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--c-wrong", type=float, default=5.0)
    ap.add_argument("--c-severe", type=float, default=20.0)
    ap.add_argument("--c-defer", type=float, default=0.3)
    a = ap.parse_args()
    base = Path(a.labels_dir); run = base / "runs" / a.run
    labels = pd.read_csv(base / "labels.csv", dtype={"patient_id": str})
    dec = [json.loads(l) for l in (run / "decisions.jsonl").open() if l.strip()]
    df = build(dec, labels, a.k, a.c_wrong, a.c_severe, a.c_defer)
    table, curves, pol = summarize(df, a.eps, a.tau, a.c_wrong, a.c_severe, a.eps_severe)
    pd.set_option("display.width", 160); pd.set_option("display.precision", 3)
    print(f"{len(df)} patients; majority answer correct for {df['correct'].mean():.3f}; "
          f"severe errors if all automated: {int(df['severe'].sum())}\n")
    print("Risk-coverage (threshold swept; best_mean_reward picks the threshold on these same patients):")
    print(table.to_string(index=False))
    print("\nPolicies as deployed (no threshold tuning on these patients):")
    print(pol.to_string(index=False))
    if "gbm" not in table["method"].values:
        print("\n(gbm skipped: pip install scikit-learn)")
    curves.to_csv(run / "offline_risk_coverage.csv", index=False)
    table.to_csv(run / "offline_baselines.csv", index=False)
    pol.to_csv(run / "offline_policies.csv", index=False)
    print(f"\nSaved offline_risk_coverage.csv, offline_baselines.csv, offline_policies.csv to {run}")
    if len(df) < 200:
        print("Note: fewer than 200 patients; learned policies are shown only as a pipeline check.")


if __name__ == "__main__":
    main()
