"""Joint counts behind the hand-off gate animation: fixed rule x learned critic x outcome.

For every patient both deployed policies decide accept (automate) or defer (clinician); the outcome of the
pipeline's answer is correct, wrong or severe (severe errors are a subset of wrong ones, counted only as
severe here). The table has at most 2 x 2 x 3 cells and holds counts only, so it can be published; the
showcase page draws one synthetic dot per patient from it, in a shuffled order.

Usage:  python -m mimic.offline.gate_table --run qwen_k5_n5000   ->  <run>/offline_gate_table.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import build
from .paired_test import policies
from mimic.datasets import default_labels_dir


def gate_table(df, **kw) -> pd.DataFrame:
    pol = policies(df, seed=0, **kw)
    severe = (df["severe"] == 1).to_numpy()
    wrong = (df["correct"] == 0).to_numpy()
    outcome = np.where(severe, "severe", np.where(wrong, "wrong", "correct"))
    t = pd.DataFrame({"fixed_accept": pol["fixed_rule"].astype(int), "critic_accept": pol["dist_critic"].astype(int),
                      "outcome": outcome})
    return t.value_counts().rename("n").reset_index().sort_values(["fixed_accept", "critic_accept", "outcome"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default=default_labels_dir())
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int)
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
    t = gate_table(df, tau=a.tau, c_wrong=a.c_wrong, c_severe=a.c_severe, eps_severe=a.eps_severe)
    t.to_csv(run / "offline_gate_table.csv", index=False)
    print(f"{len(df)} patients\n{t.to_string(index=False)}\n-> {run / 'offline_gate_table.csv'}")


if __name__ == "__main__":
    main()
