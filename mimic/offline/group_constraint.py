"""Per-group safety constraint for the learned deferral critic (a constrained one-step decision).

The critic automates a patient iff E[r_accept] = P(correct) - c_wrong P(wrong) - c_severe P(severe) beats
the hand-off reward. The global barrier (baselines.dist_pcbf) bounds the severe rate over all automated
patients; here each group g gets its own bound,

    maximise  E[reward]   subject to   P(severe | automated, group g) <= eps   for every group g,

solved with one Lagrange multiplier per group: automate iff
    P(correct) - c_wrong P(wrong) - (c_severe + lambda_g) P(severe) > r_defer.
lambda_g is the smallest value on a grid whose empirical severe rate among automated patients of group g
stays <= eps, chosen on inner out-of-fold predictions of the training folds only (nested cross-validation,
as for the global barrier); the held-out fold is scored with the outer model and the chosen lambda_g.
Groups use only what is known at decision time (the pipeline's majority answer, age, race, admissions).

Compared on the same patients: the unconstrained critic, a global constraint (one lambda for everyone,
same eps), and the per-group constraint. Repeated over several cross-validation splits. Aggregates only.

Usage:  MIMIC_DATASET=full python -m mimic.offline.group_constraint --run qwen_k5_n5000 [--eps 0.002]
        -> <run>/offline_group_constraint.csv (overall), offline_group_constraint_groups.csv (per group)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mimic.datasets import default_db, default_labels_dir

from .baselines import _folds, _softmax_predict, _std, fit_softmax, outcome_classes
from .dataset import EXTRA_FEATURES, FEATURES, build
from .error_map import groups, record_context
from .paired_test import exact_mcnemar

LAMBDAS = np.r_[0, np.geomspace(1, 1e5, 26)]


def _accept(P, lam, c_wrong, c_severe, r_defer):
    return P[:, 0] - c_wrong * P[:, 1] - (c_severe + lam) * P[:, 2] > r_defer


def choose_lambda(P, sev, g, eps, c_wrong, c_severe, r_defer) -> dict:
    """Smallest lambda per group (key None = one global lambda if g is None) meeting the severe bound."""
    out = {}
    for name in (np.unique(g) if g is not None else [None]):
        m = np.ones(len(P), bool) if name is None else (g == name)
        lam = LAMBDAS[-1]
        for l in LAMBDAS:
            acc = _accept(P[m], l, c_wrong, c_severe, r_defer[m])
            if acc.sum() == 0 or sev[m][acc].mean() <= eps:
                lam = l
                break
        out[name] = lam
    return out


def constrained_policies(df, g, eps, c_wrong=5.0, c_severe=20.0, folds=5, seed=0, features=FEATURES):
    """Out-of-fold accept masks: unconstrained critic, global constraint, per-group constraint."""
    X = df[features].to_numpy(float); cls = outcome_classes(df); Y = np.eye(3)[cls]
    sev = cls == 2; rd = df["r_defer"].to_numpy(float); g = np.asarray(g)
    acc = {k: np.zeros(len(df), bool) for k in ("critic", "global", "per_group")}
    lam_log = []
    for train, test in _folds(len(df), folds, seed):
        Xs = _std(X, train)
        Pt = _softmax_predict(Xs[test], fit_softmax(Xs[train], Y[train]))
        inner = np.zeros((len(train), 3))                  # inner out-of-fold predictions, training part only
        for itr, ite in _folds(len(train), folds, seed + 1):
            Xi = _std(X[train], itr)
            inner[ite] = _softmax_predict(Xi[ite], fit_softmax(Xi[itr], Y[train][itr]))
        lg = choose_lambda(inner, sev[train], None, eps, c_wrong, c_severe, rd[train])[None]
        lp = choose_lambda(inner, sev[train], g[train], eps, c_wrong, c_severe, rd[train])
        acc["critic"][test] = _accept(Pt, 0.0, c_wrong, c_severe, rd[test])
        acc["global"][test] = _accept(Pt, lg, c_wrong, c_severe, rd[test])
        lam_test = np.array([lp.get(x, LAMBDAS[-1]) for x in g[test]])      # unseen group: most cautious
        acc["per_group"][test] = Pt[:, 0] - c_wrong * Pt[:, 1] - (c_severe + lam_test) * Pt[:, 2] > rd[test]
        lam_log.append({"global": lg, **{str(k): v for k, v in lp.items()}})
    return acc, lam_log


def evaluate(df, acc, g):
    wrong = (df["correct"] == 0).to_numpy(); sev = (df["severe"] == 1).to_numpy()
    ra, rd = df["r_accept"].to_numpy(float), df["r_defer"].to_numpy(float)
    overall, per = [], []
    for k, a in acc.items():
        rates = {name: (sev[a & (g == name)].sum() / max((a & (g == name)).sum(), 1)) for name in np.unique(g)}
        overall.append({"policy": k, "coverage": a.mean(), "wrong_auto": int((a & wrong).sum()),
                        "severe_auto": int((a & sev).sum()), "mean_reward": float(np.where(a, ra, rd).mean()),
                        "worst_group_severe_rate": max(rates.values()),
                        "groups_over_eps": None})
        for name in np.unique(g):
            m = g == name
            per.append({"policy": k, "group": name, "n": int(m.sum()), "coverage": a[m].mean(),
                        "wrong_auto": int((a & wrong & m).sum()), "severe_auto": int((a & sev & m).sum()),
                        "severe_rate_auto": rates[name]})
    return overall, per


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default=default_labels_dir())
    ap.add_argument("--run", required=True)
    ap.add_argument("--db", default=default_db())
    ap.add_argument("--eps", type=float, default=0.002, help="bound on P(severe | automated) per group")
    ap.add_argument("--dims", nargs="+", default=["majority answer", "race", "age", "admissions up to index"])
    ap.add_argument("--seeds", type=int, default=10, help="cross-validation splits to repeat over")
    ap.add_argument("--features", nargs="+", default=["base", "+ascvd"],
                    help="critic feature sets: base = the deployed FEATURES; +ascvd adds ASCVD codes seen in the "
                         "diagnosis list but ascvd=false (found by error_map: the critic's automated severe errors)")
    a = ap.parse_args()
    base = Path(a.labels_dir); run = base / "runs" / a.run
    labels = pd.read_csv(base / "labels.csv", dtype={"patient_id": str})
    dec = [json.loads(l) for l in (run / "decisions.jsonl").open() if l.strip()]
    df = build(dec, labels).merge(labels[["patient_id", "age", "sex", "ldl", "total_chol", "hdl"]], on="patient_id")
    df = df.merge(record_context(a.db, labels).rename(columns={"race": "race_raw"}), on="patient_id")
    G = groups(df)
    rows, prow = [], []
    for fs in a.features:
      feats = FEATURES + EXTRA_FEATURES.get(fs, [])
      for dim in a.dims:
        obs, g = G[dim]
        assert obs, f"{dim} is not observable at decision time"
        g = g.to_numpy().astype(str)
        for s in range(a.seeds):
            acc, lam = constrained_policies(df, g, a.eps, seed=s, features=feats)
            ov, per = evaluate(df, acc, g)
            for r in ov:
                r.update(features=fs, dimension=dim, split_seed=s, eps=a.eps)
                if r["policy"] == "per_group":
                    b, c, p = exact_mcnemar(acc["per_group"] & (df["severe"] == 1).to_numpy(),
                                            acc["critic"] & (df["severe"] == 1).to_numpy())
                    r.update(mcnemar_severe_vs_critic=f"{b}/{c}", p_severe_vs_critic=p)
            rows += ov
            prow += [{**r, "features": fs, "dimension": dim, "split_seed": s} for r in per]
    res, pg = pd.DataFrame(rows), pd.DataFrame(prow)
    res.to_csv(run / "offline_group_constraint.csv", index=False)
    pg.to_csv(run / "offline_group_constraint_groups.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.precision", 4)
    agg = res.groupby(["features", "dimension", "policy"]).agg(coverage=("coverage", "mean"), wrong_auto=("wrong_auto", "mean"),
                                                   severe_auto=("severe_auto", "mean"), reward=("mean_reward", "mean"),
                                                   worst_group=("worst_group_severe_rate", "mean"))
    print(f"eps = {a.eps}, mean over {a.seeds} splits\n{agg.round(4).to_string()}\n")


if __name__ == "__main__":
    main()
