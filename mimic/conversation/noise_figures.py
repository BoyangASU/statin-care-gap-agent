"""Figures for the extraction-noise study (mimic.conversation.noise_study).

  python -m mimic.conversation.noise_figures --labels-dir results_mimic/demo
  -> <labels-dir>/noise_study/fig10_noise_matched, fig11_noise_eps_transfer (PNG + PDF)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from mimic.figures import MUTED, POLICY, _save, plt
from mimic.datasets import default_labels_dir

KEYS = ["ask_all", "voi", "expected", "nobarrier", "dfqi"]
ALIAS = {"dist_nobarrier": "nobarrier"}


def _mean_sem(df, by, col):
    g = df.groupby(by)[col]
    return g.mean(), 1.96 * g.sem()


def fig_matched(df, out):
    df = df.assign(method=df.method.replace(ALIAS))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for a, col, title, pct in ((ax[0], "accuracy", "Accuracy", True), (ax[1], "severe_rate", "Severe errors", True),
                               (ax[2], "questions", "Questions per interview", False)):
        for k in KEYS:
            d = df[df.method == k]
            m, e = _mean_sem(d, "rho", col)
            a.errorbar(m.index, m.values, yerr=e.values, color=POLICY[k][1], marker="o", ms=5, lw=2,
                       capsize=3, label=POLICY[k][0], ls="--" if k == "nobarrier" else "-")
        a.set_title(title); a.set_xlabel("Extraction noise ρ (share of answers misread)")
        if pct:
            a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    h = [Line2D([], [], color=POLICY[k][1], marker="o", lw=2, ls="--" if k == "nobarrier" else "-",
                label=POLICY[k][0]) for k in KEYS]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=10)
    fig.suptitle("Controlled extraction noise: all question policies degrade alike", x=0.01, ha="left",
                 y=1.17, fontsize=14, fontweight="bold")
    _save(fig, out, "fig10_noise_matched", "Scripted patient and speaker, 35 Demo scenarios, held-out 2-fold, "
          "30 seeds (new logs and noise each); error bars: 95% CI over seeds. Train and test at the same ρ.")


def fig_eps_transfer(eps, tr, out):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.0))
    for a, col, title in ((ax[0], "severe_rate", "Barrier sweep at ρ = 0.2: severe errors"),
                          (ax[1], "questions", "Barrier sweep at ρ = 0.2: questions")):
        m, e = _mean_sem(eps, "eps", col)
        a.errorbar(m.index, m.values, yerr=e.values, color=POLICY["dfqi"][1], marker="o", lw=2, capsize=3)
        a.set_xscale("log"); a.set_xlabel("Barrier threshold ε (1 = no barrier)"); a.set_title(title, fontsize=11.5)
        if col == "severe_rate":
            a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); a.set_ylim(0, None)
    a = ax[2]
    for k in ("expected", "dfqi"):
        d = tr[tr.method == k]
        m, e = _mean_sem(d, "rho_train", "severe_rate")
        a.errorbar(m.index, m.values, yerr=e.values, color=POLICY[k][1], marker="o", lw=2, capsize=3,
                   label=POLICY[k][0])
    a.set_title("Noisy logs: test at ρ = 0.2", fontsize=11.5); a.set_xlabel("Noise in the training logs ρ_train")
    a.set_ylabel("Severe errors"); a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); a.set_ylim(0, None)
    a.legend(fontsize=9, loc="lower right")
    _save(fig, out, "fig11_noise_eps_transfer", "Scripted patient and speaker, 35 Demo scenarios, held-out, 30 seeds; "
          "error bars: 95% CI over seeds.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default=default_labels_dir())
    a = ap.parse_args()
    out = Path(a.labels_dir) / "noise_study"
    fig_matched(pd.read_csv(out / "matched.csv"), out)
    fig_eps_transfer(pd.read_csv(out / "eps.csv"), pd.read_csv(out / "transfer.csv"), out)
    print(f"Figures in {out}")


if __name__ == "__main__":
    main()
