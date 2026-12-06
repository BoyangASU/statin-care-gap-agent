"""Figures for the synthetic event-time study (reads rows.jsonl from run_synthetic).

    python -m mimic.events.figures --rows results_mimic/events/synthetic/rows.jsonl \
        --out-dir results_mimic/events/synthetic
Writes fig_events_accuracy.{png,pdf} and fig_events_barrier.{png,pdf}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# fixed method -> color/marker (color follows the method in every panel)
STYLE = {
    "pcbf": ("#257de0", "o", "PCBF flow (TD, distributional)"),
    "pcbf_lam0": ("#6a4ce2", "v", "PCBF flow, λ = 0"),
    "pcbf_nocens": ("#ee7fac", "^", "PCBF flow, censored rows dropped"),
    "expected_td": ("#f47230", "s", "Expected TD (mean + exponential)"),
    "mc_flow": ("#f2a600", "D", "MC flow (complete cases only)"),
    "dt_hazard": ("#00b894", "P", "Discrete-time hazard (direct, censoring-aware)"),
}
MARKER_TITLE = {0.3: "latent risk nearly observed (marker sd 0.3)",
                1.5: "latent risk mostly hidden (marker sd 1.5)"}


def _style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def load(rows_path: str) -> pd.DataFrame:
    flat = []
    for line in open(rows_path):
        r = json.loads(line)
        d = {k: r.get(k) for k in ("censor_max", "marker_sd", "seed", "method", "brier", "mae_untreated_risk")}
        for b in r["decision"]["barrier"]:
            d[f"viol_{b['eps']:g}"] = b["violation_rate"]
            d[f"alert_{b['eps']:g}"] = b["alert_rate"]
        flat.append(d)
    return pd.DataFrame(flat)


def fig_accuracy(df: pd.DataFrame, out: Path):
    markers = sorted(df["marker_sd"].unique())
    fig, axes = plt.subplots(2, len(markers), figsize=(5.2 * len(markers), 7.2), squeeze=False)
    metrics = [("mae_untreated_risk", "MAE of untreated 1-year risk\n(vs. oracle, lower is better)"),
               ("brier", "1-year ASCVD Brier score\n(lower is better)")]
    for j, ms in enumerate(markers):
        sub = df[df["marker_sd"] == ms]
        for i, (col, lab) in enumerate(metrics):
            ax = axes[i, j]
            for meth, (c, mk, name) in STYLE.items():
                s = sub[sub["method"] == meth].groupby("censor_max")[col]
                if s.ngroups == 0:
                    continue
                m, e = s.mean(), s.std().fillna(0)
                ax.errorbar(m.index, m.values, yerr=e.values, color=c, marker=mk, markersize=7,
                            linewidth=2, capsize=3, label=name)
            if col == "brier":
                o = sub[sub["method"] == "oracle"].groupby("censor_max")[col].mean()
                ax.plot(o.index, o.values, color="#555555", linestyle="--", linewidth=1.5, label="Oracle risk")
            ax.set_yscale("log")   # the complete-case baseline would otherwise flatten the rest
            ax.set_xlabel("max follow-up per patient (years); smaller = more censoring")
            ax.set_ylabel(lab + "\n(log scale)")
            ax.set_xticks(sorted(sub["censor_max"].unique()))
            if i == 0:
                ax.set_title(MARKER_TITLE.get(ms, f"marker sd {ms:g}"), fontsize=11)
            _style_axes(ax)
    h, l = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Synthetic patients: accuracy of the learned event-time distribution", fontsize=12)
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_events_accuracy.{ext}", dpi=200)
    plt.close(fig)


def fig_barrier(df: pd.DataFrame, out: Path, censor_max: float = 4.0, eps=(0.1, 0.15, 0.2)):
    markers = sorted(df["marker_sd"].unique())
    fig, axes = plt.subplots(1, len(markers), figsize=(5.2 * len(markers), 4.4), squeeze=False)
    for j, ms in enumerate(markers):
        ax = axes[0, j]
        sub = df[(df["marker_sd"] == ms) & (df["censor_max"] == censor_max)]
        for meth, (c, mk, name) in list(STYLE.items()) + [("oracle", ("#555555", "*", "Oracle risk"))]:
            s = sub[sub["method"] == meth]
            if s.empty:
                continue
            xs = [s[f"alert_{e:g}"].mean() for e in eps]
            ys = [s[f"viol_{e:g}"].mean() for e in eps]
            ax.plot(xs, ys, color=c, marker=mk, markersize=8, linewidth=1.5, label=name)
        ax.set_xlabel("share of patients prompted (alert rate)")
        ax.set_ylabel("barrier violations: silent decisions\nwith true 1-year risk > eps")
        ax.set_title(MARKER_TITLE.get(ms, f"marker sd {ms:g}") + f"\nmax follow-up {censor_max:g} y; "
                     f"points: eps = {', '.join(f'{e:g}' for e in eps)}", fontsize=10)
        _style_axes(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_events_barrier.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load(a.rows)
    fig_accuracy(df, out)
    cm = 4.0 if (df["censor_max"] == 4.0).any() else float(df["censor_max"].iloc[0])
    fig_barrier(df, out, censor_max=cm)
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
