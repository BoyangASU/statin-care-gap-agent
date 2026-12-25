"""Learning curve for the learned deferral critic: how its advantage over the fixed rule grows with data.

For each training size m, every patient is scored out of fold: the data are split into 5 folds, and for
each test fold the distributional critic (same model as baselines.py) is trained on m patients drawn
from the other folds. The deployed critic policy (accept iff E[r_accept] > r_defer) and the critic's
risk-coverage area (AURC) are then measured on all patients, so every training size is evaluated on the
same patients. The fixed rule needs no training and is the same at every m. Repeats vary the fold split
and the training subsample.

Prints and saves aggregate numbers only (offline_learning_curve.csv, offline_learning_curve_runs.csv).

Usage:  python -m mimic.offline.learning_curve --run qwen_k5_n5000 [--sizes 100 250 500 1000 2000 4000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import _folds, _softmax_predict, _trapz, fit_softmax, outcome_classes, risk_coverage
from .dataset import FEATURES, build
from mimic.datasets import default_labels_dir


def critic_q(df, m, seed, folds=5, c_wrong=5.0, c_severe=20.0):
    """Out-of-fold E[r_accept] with the critic trained on m patients from the training folds."""
    X = df[FEATURES].to_numpy(float); Y = np.eye(3)[outcome_classes(df)]
    rng = np.random.default_rng(seed + 1000)
    P = np.zeros((len(df), 3))
    for train, test in _folds(len(df), folds, seed):
        tr = rng.choice(train, size=min(m, len(train)), replace=False)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Xs = (X - mu) / sd
        P[test] = _softmax_predict(Xs[test], fit_softmax(Xs[tr], Y[tr]))
    return P[:, 0] - P[:, 1] * c_wrong - P[:, 2] * c_severe


def policy_metrics(df, accept):
    wrong = (df["correct"] == 0).to_numpy(); severe = (df["severe"] == 1).to_numpy()
    na = int(accept.sum())
    return {"wrong_auto": int((accept & wrong).sum()), "severe_auto": int((accept & severe).sum()),
            "coverage": float(accept.mean()), "risk": float((accept & wrong).sum() / na) if na else 0.0,
            "mean_reward": float(np.where(accept, df["r_accept"], df["r_defer"]).mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default=default_labels_dir())
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int)
    ap.add_argument("--sizes", type=int, nargs="+", default=[100, 250, 500, 1000, 2000, 4000])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--c-wrong", type=float, default=5.0)
    ap.add_argument("--c-severe", type=float, default=20.0)
    ap.add_argument("--c-defer", type=float, default=0.3)
    a = ap.parse_args()
    base = Path(a.labels_dir); run = base / "runs" / a.run
    labels = pd.read_csv(base / "labels.csv", dtype={"patient_id": str})
    dec = [json.loads(l) for l in (run / "decisions.jsonl").open() if l.strip()]
    df = build(dec, labels, a.k, a.c_wrong, a.c_severe, a.c_defer)
    n_train = len(df) - -(-len(df) // 5)            # size of the training folds
    sizes = sorted({min(s, n_train) for s in a.sizes})

    fixed_accept = ((df["agree"] >= a.tau) & (df["majority_verified"] == 1)).to_numpy()
    fixed = policy_metrics(df, fixed_accept)
    fixed_score = ((df["agree"] < a.tau) | (df["majority_verified"] < 1)).astype(float) + (1 - df["agree"]) * 0.01
    fixed_rc = risk_coverage(df, fixed_score.to_numpy())
    fixed_aurc = float(_trapz(fixed_rc["risk"], fixed_rc["coverage"]))

    runs = []
    r_defer = df["r_defer"].to_numpy()
    for m in sizes:
        for r in range(a.repeats):
            q = critic_q(df, m, seed=r, c_wrong=a.c_wrong, c_severe=a.c_severe)
            met = policy_metrics(df, q > r_defer)
            rc = risk_coverage(df, -q)
            runs.append({"train_size": m, "repeat": r, **met, "aurc": float(_trapz(rc["risk"], rc["coverage"]))})
    rd = pd.DataFrame(runs)
    for k in ("wrong_auto", "severe_auto", "mean_reward", "aurc"):
        rd[f"{k}_minus_fixed"] = rd[k] - (fixed_aurc if k == "aurc" else fixed[k])

    def q10(x): return x.quantile(0.1)
    def q90(x): return x.quantile(0.9)
    cols = ["wrong_auto", "severe_auto", "coverage", "risk", "mean_reward", "aurc"]
    summ = rd.groupby("train_size")[cols].agg(["median", q10, q90])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ["share_fewer_wrong_than_fixed"] = rd.groupby("train_size")["wrong_auto_minus_fixed"].apply(lambda d: (d < 0).mean())
    summ["share_fewer_severe_than_fixed"] = rd.groupby("train_size")["severe_auto_minus_fixed"].apply(lambda d: (d < 0).mean())
    summ = summ.reset_index()

    pd.set_option("display.width", 170); pd.set_option("display.precision", 4)
    print(f"{len(df)} patients; {a.repeats} repeats per size; training folds hold {n_train} patients")
    print(f"fixed rule (tau={a.tau}): wrong_auto {fixed['wrong_auto']}, severe_auto {fixed['severe_auto']}, "
          f"coverage {fixed['coverage']:.3f}, risk {fixed['risk']:.4f}, mean_reward {fixed['mean_reward']:.3f}, "
          f"aurc {fixed_aurc:.3e}\n")
    show = ["train_size", "wrong_auto_median", "wrong_auto_q10", "wrong_auto_q90", "severe_auto_median",
            "coverage_median", "risk_median", "mean_reward_median", "aurc_median",
            "share_fewer_wrong_than_fixed", "share_fewer_severe_than_fixed"]
    print("Critic as deployed, by training size (median and 10th-90th percentile over repeats):")
    print(summ[show].to_string(index=False))
    summ.insert(1, "fixed_wrong_auto", fixed["wrong_auto"]); summ.insert(2, "fixed_severe_auto", fixed["severe_auto"])
    summ.insert(3, "fixed_aurc", fixed_aurc)
    summ.to_csv(run / "offline_learning_curve.csv", index=False)
    rd.to_csv(run / "offline_learning_curve_runs.csv", index=False)
    print(f"\nSaved offline_learning_curve.csv, offline_learning_curve_runs.csv to {run}")


if __name__ == "__main__":
    main()
