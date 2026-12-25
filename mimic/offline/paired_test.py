"""Paired significance tests between deployed deferral policies on the same patients.

Every policy decides accept/defer for the same patients (learned policies out of fold, as in
baselines.py), so differences are paired. For each comparison (policy A minus policy B):

    paired bootstrap   resample patients with replacement, recompute both policies' metrics on the same
                       resample; 95% percentile CI and a two-sided bootstrap p-value for the difference in
                       wrong automated, severe automated, coverage, risk and mean reward
    exact McNemar      on the per-patient indicator "automated and wrong" (and "automated and severe"):
                       discordant patients only, exact two-sided binomial p-value

Comparisons: dist_critic vs fixed_rule and vs rule_material as deployed, and dist_critic at matched
coverage (it automates the same number of patients as the fixed rule, picked by its own score), which
separates "better ranking" from "automates fewer patients".
The bootstrap keeps the out-of-fold predictions fixed; --fold-seeds repeats the whole comparison with
other cross-validation splits to show how much the result depends on the split.
Prints and saves aggregate numbers only (offline_paired_tests.csv, offline_paired_seeds.csv).

Usage:  python -m mimic.offline.paired_test --run qwen_k5_n1000 [--boot 10000] [--fold-seeds 10]
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import critic
from .dataset import build
from mimic.datasets import default_labels_dir

METRICS = ["wrong_auto", "severe_auto", "coverage", "risk", "mean_reward"]


def policies(df, tau=0.8, c_wrong=5.0, c_severe=20.0, eps_severe=0.01, seed=0):
    """Accept masks for the deployed policies; learned ones out of fold with the given split seed."""
    _, q, passes = critic(df, c_wrong, c_severe, eps_severe, seed=seed)
    r_defer = df["r_defer"].to_numpy()
    verified = (df["majority_verified"] == 1).to_numpy()
    agree = (df["agree"] >= tau).to_numpy()
    fixed = agree & verified
    pol = {"fixed_rule": fixed,
           "rule_material": agree & (verified | (df["maj_immaterial_only"] == 1).to_numpy()),
           "dist_critic": q > r_defer,
           "dist_pcbf": (q > r_defer) & passes}
    # critic ranking at the fixed rule's coverage: accept the n patients with the highest E[r_accept]
    n = int(fixed.sum())
    matched = np.zeros(len(df), bool)
    matched[np.argsort(-q, kind="stable")[:n]] = True
    pol["dist_critic@fixed_coverage"] = matched
    return pol


def metrics(accept, wrong, severe, ra, rd):
    """Metrics for one accept mask; works on (n,) or batched (B, n) arrays."""
    na = accept.sum(-1)
    wa = (accept & wrong).sum(-1)
    return {"wrong_auto": wa, "severe_auto": (accept & severe).sum(-1), "coverage": accept.mean(-1),
            "risk": np.where(na > 0, wa / np.maximum(na, 1), 0.0),
            "mean_reward": np.where(accept, ra, rd).mean(-1)}


def exact_mcnemar(x, y):
    """Two-sided exact McNemar on paired binary indicators x (policy A) and y (policy B)."""
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    m = b + c
    if m == 0:
        return b, c, 1.0
    p = 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m
    return b, c, min(1.0, p)


def compare(df, pol, a, b, boot=10000, seed=0):
    wrong = (df["correct"] == 0).to_numpy(); severe = (df["severe"] == 1).to_numpy()
    ra = df["r_accept"].to_numpy(float); rd = df["r_defer"].to_numpy(float)
    A, B = pol[a], pol[b]
    ma, mb = metrics(A, wrong, severe, ra, rd), metrics(B, wrong, severe, ra, rd)
    rng = np.random.default_rng(seed)
    n = len(df); rows = []
    # batched resampling keeps memory bounded
    diffs = {k: [] for k in METRICS}
    for start in range(0, boot, 1000):
        idx = rng.integers(0, n, size=(min(1000, boot - start), n))
        da = metrics(A[idx], wrong[idx], severe[idx], ra[idx], rd[idx])
        db = metrics(B[idx], wrong[idx], severe[idx], ra[idx], rd[idx])
        for k in METRICS:
            diffs[k].append(da[k] - db[k])
    for k in METRICS:
        d = np.concatenate(diffs[k])
        p_boot = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        rows.append({"A": a, "B": b, "metric": k, "A_value": float(ma[k]), "B_value": float(mb[k]),
                     "diff_A_minus_B": float(ma[k] - mb[k]), "ci_low": float(np.percentile(d, 2.5)),
                     "ci_high": float(np.percentile(d, 97.5)), "p_bootstrap": float(p_boot)})
    for name, ind in (("wrong_auto", wrong), ("severe_auto", severe)):
        only_a, only_b, p = exact_mcnemar(A & ind, B & ind)
        rows.append({"A": a, "B": b, "metric": f"mcnemar_{name}", "A_value": only_a, "B_value": only_b,
                     "diff_A_minus_B": only_a - only_b, "ci_low": np.nan, "ci_high": np.nan,
                     "p_bootstrap": np.nan, "p_exact": p})
    return rows


PAIRS = [("dist_critic", "fixed_rule"), ("dist_critic", "rule_material"),
         ("dist_critic@fixed_coverage", "fixed_rule"), ("dist_pcbf", "fixed_rule")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default=default_labels_dir())
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--fold-seeds", type=int, default=10, help="extra cross-validation splits to repeat over")
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--eps-severe", type=float, default=0.01)
    ap.add_argument("--c-wrong", type=float, default=5.0)
    ap.add_argument("--c-severe", type=float, default=20.0)
    ap.add_argument("--c-defer", type=float, default=0.3)
    a = ap.parse_args()
    base = Path(a.labels_dir); run = base / "runs" / a.run
    labels = pd.read_csv(base / "labels.csv", dtype={"patient_id": str})
    dec = [json.loads(l) for l in (run / "decisions.jsonl").open() if l.strip()]
    df = build(dec, labels, a.k, a.c_wrong, a.c_severe, a.c_defer)
    kw = dict(tau=a.tau, c_wrong=a.c_wrong, c_severe=a.c_severe, eps_severe=a.eps_severe)

    pol = policies(df, seed=0, **kw)
    rows = []
    for x, y in PAIRS:
        rows += compare(df, pol, x, y, a.boot)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 170); pd.set_option("display.precision", 4)
    print(f"{len(df)} patients; paired bootstrap B={a.boot}; learned policies out of fold (split seed 0)\n")
    boot = res[~res["metric"].str.startswith("mcnemar")]
    print(boot[["A", "B", "metric", "A_value", "B_value", "diff_A_minus_B", "ci_low", "ci_high",
                "p_bootstrap"]].to_string(index=False))
    mc = res[res["metric"].str.startswith("mcnemar")].rename(
        columns={"A_value": "only_A", "B_value": "only_B"})
    print("\nExact McNemar (patients automated-and-wrong / automated-and-severe under only one policy):")
    print(mc[["A", "B", "metric", "only_A", "only_B", "p_exact"]].to_string(index=False))

    seeds = []
    for s in range(a.fold_seeds):
        p = policies(df, seed=s, **kw)
        wrong = (df["correct"] == 0).to_numpy(); severe = (df["severe"] == 1).to_numpy()
        ra = df["r_accept"].to_numpy(float); rd = df["r_defer"].to_numpy(float)
        for name in ("dist_critic", "dist_critic@fixed_coverage", "dist_pcbf"):
            m = metrics(p[name], wrong, severe, ra, rd)
            _, _, pw = exact_mcnemar(p[name] & wrong, p["fixed_rule"] & wrong)
            seeds.append({"split_seed": s, "policy": name, **{k: float(v) for k, v in m.items()},
                          "p_exact_wrong_vs_fixed": pw})
    sd = pd.DataFrame(seeds)
    if len(sd):
        print(f"\nAcross {a.fold_seeds} cross-validation splits (fixed_rule does not depend on the split):")
        print(sd.groupby("policy")[METRICS + ["p_exact_wrong_vs_fixed"]]
              .agg(["min", "median", "max"]).round(4).T.to_string())
    res.to_csv(run / "offline_paired_tests.csv", index=False)
    sd.to_csv(run / "offline_paired_seeds.csv", index=False)
    print(f"\nSaved offline_paired_tests.csv, offline_paired_seeds.csv to {run}")


if __name__ == "__main__":
    main()
