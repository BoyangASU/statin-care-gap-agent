"""Baseline deferral policies on an offline dataset, compared by risk-coverage.

Each policy gives every patient a defer score (higher = defer first). Sweeping a threshold over the
score traces a risk-coverage curve: coverage = share automated, risk = error rate among automated.
Learned policies are scored out of fold (patient-level cross-validation), never on their training rows.

    fixed_rule       today's pipeline: defer if agreement < tau or the majority failed the verifier
    agreement        1 - agreement (self-consistency alone)
    verifier_only    verifier failure, then agreement as a tie-break
    logistic         cost-weighted logistic regression on all features (numpy, no extra dependency)
    oracle           defers exactly the wrong answers first (upper bound)

Usage:  python -m mimic.offline.baselines --labels-dir results_mimic/demo --run qwen_k3_v3 [--eps 0.05]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 2 renamed trapz

from .dataset import FEATURES, build


def fit_logistic(X, y, w, l2=1.0, iters=500, lr=0.1):
    """Weighted L2 logistic regression by gradient descent; X already standardised."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    beta = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ beta))
        g = Xb.T @ (w * (p - y)) / w.sum() + l2 * np.r_[beta[:-1], 0] / len(X)
        beta -= lr * g
    return beta


def logistic_scores(df, folds=5, seed=0, severe_weight=4.0):
    """Out-of-fold P(wrong) from a cost-weighted logistic regression."""
    X = df[FEATURES].to_numpy(float); y = 1 - df["correct"].to_numpy(float)
    w = 1 + (severe_weight - 1) * df["severe"].to_numpy(float)
    idx = np.random.default_rng(seed).permutation(len(df)); out = np.zeros(len(df))
    for f in range(folds):
        test = idx[f::folds]; train = np.setdiff1d(idx, test)
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-9
        beta = fit_logistic((X[train] - mu) / sd, y[train], w[train])
        Xt = np.hstack([(X[test] - mu) / sd, np.ones((len(test), 1))])
        out[test] = 1 / (1 + np.exp(-Xt @ beta))
    return out


def scores(df, tau=0.8):
    s = {"fixed_rule": ((df["agree"] < tau) | (df["majority_verified"] < 1)).astype(float) + (1 - df["agree"]) * 0.01,
         "agreement": 1 - df["agree"],
         "verifier_only": (1 - df["majority_verified"]) + (1 - df["agree"]) * 0.01,
         "logistic": logistic_scores(df),
         "oracle": 1 - df["correct"] + df["severe"]}
    return {k: np.asarray(v, float) for k, v in s.items()}


def risk_coverage(df, score):
    """Accept patients in order of increasing score; one point per coverage level."""
    order = np.argsort(score, kind="stable")
    wrong = 1 - df["correct"].to_numpy()[order]; sev = df["severe"].to_numpy()[order]
    n = np.arange(1, len(df) + 1)
    pts = pd.DataFrame({"coverage": n / len(df), "risk": np.cumsum(wrong) / n,
                        "severe_rate": np.cumsum(sev) / n, "n_auto": n})
    return pd.concat([pd.DataFrame([{"coverage": 0.0, "risk": 0.0, "severe_rate": 0.0, "n_auto": 0}]), pts])


def summarize(df, eps=0.05, tau=0.8):
    rows, curves = [], []
    for name, s in scores(df, tau).items():
        rc = risk_coverage(df, s); rc["method"] = name; curves.append(rc)
        ok = rc[rc["risk"] <= eps]
        rows.append({"method": name, "aurc": float(_trapz(rc["risk"], rc["coverage"])),
                     f"coverage_at_risk<={eps}": float(ok["coverage"].max()),
                     "severe_auto_at_that_coverage": int(round(ok.loc[ok["coverage"].idxmax(), "severe_rate"] *
                                                               ok.loc[ok["coverage"].idxmax(), "n_auto"]))})
    fixed = df[(df["agree"] >= tau) & (df["majority_verified"] == 1)]
    rule = {"coverage": len(fixed) / len(df), "risk": 1 - fixed["correct"].mean() if len(fixed) else 0.0,
            "severe_auto": int(fixed["severe"].sum())}
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True), rule


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default="results_mimic/demo")
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int)
    ap.add_argument("--eps", type=float, default=0.05, help="target error rate among automated patients")
    ap.add_argument("--tau", type=float, default=0.8)
    a = ap.parse_args()
    base = Path(a.labels_dir); run = base / "runs" / a.run
    labels = pd.read_csv(base / "labels.csv", dtype={"patient_id": str})
    dec = [json.loads(l) for l in (run / "decisions.jsonl").open() if l.strip()]
    df = build(dec, labels, a.k)
    table, curves, rule = summarize(df, a.eps, a.tau)
    pd.set_option("display.width", 160)
    print(f"{len(df)} patients; majority answer correct for {df['correct'].mean():.3f}; "
          f"severe errors if all automated: {int(df['severe'].sum())}")
    print(f"Today's rule (tau={a.tau}): coverage {rule['coverage']:.3f}, risk {rule['risk']:.3f}, "
          f"severe automated {rule['severe_auto']}\n")
    print(table.to_string(index=False))
    curves.to_csv(run / "offline_risk_coverage.csv", index=False)
    table.to_csv(run / "offline_baselines.csv", index=False)
    print(f"\nSaved curves to {run / 'offline_risk_coverage.csv'}")
    if len(df) < 200:
        print("Note: fewer than 200 patients; learned policies are shown only as a pipeline check.")


if __name__ == "__main__":
    main()
