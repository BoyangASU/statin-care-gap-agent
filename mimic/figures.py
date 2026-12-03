"""Figures for the Demo results: record agent (frozen v4), offline deferral, conversation policies.

  python -m mimic.figures --labels-dir results_mimic/demo

Reads what the runs already saved (no model calls) and writes PNG + PDF to <labels-dir>/figures/:
  fig1_record_agent       runs/<record-run>/decisions.jsonl + labels.csv (pipeline stages of the v4 agent)
  fig2_conversation       interviews/conv_*/interviews.jsonl (all policies, same 35 scenarios)
  fig3_heldout            interviews/heldout_*_fold{k}/interviews.jsonl (patient split, pooled over folds)
  fig4_offline_deferral   runs/<record-run>/offline_risk_coverage.csv (from mimic.offline.baselines)
  fig5_tokens             token cost per interview, from the conversation runs
A missing run is skipped with a note, so the script works on partial results.
"""
from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

INK, MUTED, GRID, RED = "#1f2328", "#6e7781", "#e6e8eb", "#cf222e"
POLICY = {   # key: (legend name, colour), in legend order
    "free": ("Free LLM interviewer (prototype)", "#9aa0a6"),
    "ask_all": ("Ask every topic", "#e8833a"),
    "voi": ("Value-of-information rule", "#2e9e6a"),
    "expected": ("Expected-value FQI (no barrier)", "#8c6bd1"),
    "dfqi": ("Distributional FQI + PCBF (ours)", "#2463d1"),
}
STAGE = {"single pass": ("Single pass", "#b8c4d6"), "+ self-check": ("+ Verifier self-check", "#6f95d6"),
         "+ self-consistency + deferral": ("Full pipeline (k = 3 + deferral)", "#2463d1")}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 12, "axes.labelcolor": INK, "axes.edgecolor": "#8c959f",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.9, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15, "figure.facecolor": "white",
})


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _save(fig, out: Path, name: str, note: str = ""):
    if note:
        fig.text(0.0, -0.02, note, fontsize=8.5, color=MUTED, ha="left", va="top", transform=fig.transFigure)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def _policy_legend(fig, keys, loc="upper center", y=1.0, extra=()):
    handles = [Patch(color=POLICY[k][1], label=POLICY[k][0]) for k in keys] + list(extra)
    fig.legend(handles=handles, loc=loc, bbox_to_anchor=(0.5, y), ncol=min(len(handles), 3), fontsize=10,
               handlelength=1.2, columnspacing=1.6)


# ------------------------------------------------------------------ loading -------------------------
def record_summary(base: Path, run: str):
    """Pipeline-stage table of one record-agent run, plus tokens per patient."""
    from mimic import evaluation as ev
    f = base / "runs" / run / "decisions.jsonl"
    if not f.exists():
        print(f"skip record run {run}: {f} not found"); return None, None
    labels = pd.read_csv(base / "labels.csv", dtype={"patient_id": str})
    dec = ev.load_decisions(f)
    for d in dec:
        d["patient_id"] = str(d["patient_id"])
    lab = labels[labels["patient_id"].isin({d["patient_id"] for d in dec})]
    table = ev.summary_table(lab, dec)
    df = ev.config_predictions(dec).merge(lab[["patient_id", "label"]], on="patient_id")
    from mimic.conversation.evaluate import severe
    auto = ~df["full_defer"].to_numpy()
    sev = sum(severe(t, p) for t, p, a in zip(df["label"], df["full_pred"], auto) if a)
    tok = np.mean([d.get("input_tokens", 0) + d.get("output_tokens", 0) for d in dec])
    full = table.loc["+ self-consistency + deferral"]
    kpi = {"n": int(full["n"]), "severe": int(sev), "wrong_auto": int(full["wrong_automated"]),
           "deferred": int(full["deferred"]), "tokens": float(tok)}
    return table, kpi


def interview_rows(base: Path, run: str):
    f = base / "interviews" / run / "interviews.jsonl"
    if not f.exists():
        print(f"skip interview run {run}: {f} not found"); return None
    return pd.DataFrame([json.loads(line)["score"] for line in open(f)])


def policy_summary(df: pd.DataFrame, policy: str) -> dict:
    return {"policy": policy, "n": len(df), "correct": int(df.correct_after.sum()), "accuracy": df.correct_after.mean(),
            "severe": int(df.severe_after.sum()), "wrong_changes": int(df.wrong_changes.sum()),
            "questions": df.questions.mean(), "reward": df.reward.mean(),
            "unsupported": int(df.unsupported_findings.sum()), "findings": int(df.findings.sum()),
            "tokens": df["tokens"].mean() if "tokens" in df else np.nan}


def conversation_tables(base: Path, in_sample: dict, heldout: dict, folds: int):
    ins = [policy_summary(d, p) for p, r in in_sample.items() if (d := interview_rows(base, r)) is not None]
    held = []
    for p, pattern in heldout.items():
        parts = [d for k in range(folds) if (d := interview_rows(base, pattern.format(k=k))) is not None]
        if parts:
            held.append(policy_summary(pd.concat(parts), p))
    return pd.DataFrame(ins), pd.DataFrame(held)


# ------------------------------------------------------------------ figures -------------------------
def fig_record(table: pd.DataFrame, kpi: dict, out: Path, note=""):
    """The frozen agent, stage by stage: accuracy on what it automates, and how much it automates."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.3, 1]})
    stages = [s for s in STAGE if s in table.index and pd.notna(table.loc[s, "accuracy_automated"])]
    metrics = [("accuracy_automated", "Accuracy on automated cases"), ("coverage", "Coverage (share automated)")]
    w = 0.8 / len(stages); x = np.arange(len(metrics))
    for i, s in enumerate(stages):
        vals = [float(table.loc[s, m]) for m, _ in metrics]
        bars = a.bar(x + (i - (len(stages) - 1) / 2) * w, vals, w * 0.92, color=STAGE[s][1], label=STAGE[s][0])
        a.bar_label(bars, [f"{v:.1%}" for v in vals], fontsize=10, padding=3, color=INK)
    a.set_xticks(x, [m for _, m in metrics], color=INK); a.tick_params(axis="x", length=0)
    a.set_ylim(0, 1.15); a.yaxis.set_major_formatter(PercentFormatter(1.0))
    a.set_title("Record-review agent (frozen v4): each stage")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(stages), fontsize=10)
    b.axis("off"); b.set_title("Full pipeline, all patients")
    tiles = [("Severe errors automated", f"{kpi['severe']}"), ("Wrong but automated", f"{kpi['wrong_auto']} / {kpi['n']}"),
             ("Sent to a clinician", f"{kpi['deferred']} / {kpi['n']}"),
             ("Tokens per patient", f"{kpi['tokens'] / 1000:.0f}k")]
    for i, (lab, val) in enumerate(tiles):
        y = 0.88 - i * 0.25
        b.text(0.02, y, val, fontsize=20, fontweight="bold", color=RED if lab.startswith("Severe") and kpi["severe"]
               else INK, transform=b.transAxes, va="center")
        b.text(0.02, y - 0.1, lab, fontsize=10, color=MUTED, transform=b.transAxes, va="center")
    fig.tight_layout(); _save(fig, out, "fig1_record_agent", note)


def fig_conversation(ins: pd.DataFrame, out: Path, note=""):
    """All policies on the same scenarios: accuracy vs questions, and grounding of the findings."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    for _, r in ins.iterrows():
        col = POLICY[r["policy"]][1]
        a.scatter(r["questions"], r["accuracy"], s=190, color=col, zorder=3,
                  edgecolor=RED if r["severe"] else "white", linewidth=2.6 if r["severe"] else 1.2)
        a.annotate(f"{r['accuracy']:.1%}", (r["questions"], r["accuracy"]), xytext=(0, 13),
                   textcoords="offset points", ha="center", fontsize=9.5, color=INK)
    a.set_xlabel("Questions asked per interview"); a.set_ylabel("Guideline category correct")
    a.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    a.set_ylim(max(0.0, ins["accuracy"].min() - 0.08), 1.035); a.set_xlim(0, max(6, ins["questions"].max() + 1))
    a.grid(axis="x", color=GRID); a.set_title("Accuracy vs. questions\n(up and left is better)")
    s = ins[ins["findings"] > 0].reset_index(drop=True)
    rate = s["unsupported"] / s["findings"]
    bars = b.bar(range(len(s)), rate, color=[POLICY[p][1] for p in s["policy"]], width=0.7)
    b.bar_label(bars, [f"{u}/{f}" for u, f in zip(s["unsupported"], s["findings"])], fontsize=9.5, padding=3)
    b.set_xticks([]); b.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    b.set_ylim(0, max(0.1, rate.max() * 1.18)); b.set_ylabel("Unsupported findings")
    b.set_title("Findings not backed by the patient's words\n(lower is better)")
    ring = Line2D([], [], marker="o", ls="", markersize=11, markerfacecolor="white", markeredgecolor=RED,
                  markeredgewidth=2.4, label="At least one severe error")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _policy_legend(fig, [p for p in POLICY if p in set(ins["policy"])], y=1.0, extra=[ring])
    _save(fig, out, "fig2_conversation", note)


def fig_heldout(held: pd.DataFrame, out: Path, note=""):
    """Held-out patients: accuracy with 95% CI, severe errors, questions, reward."""
    fig, ax = plt.subplots(1, 4, figsize=(13, 4))
    cols = [POLICY[p][1] for p in held["policy"]]; x = np.arange(len(held))
    ci = np.array([wilson(r.correct, r.n) for r in held.itertuples()]); acc = held["accuracy"].to_numpy()
    ax[0].bar(x, acc, color=cols, width=0.7, yerr=[acc - ci[:, 0], ci[:, 1] - acc], capsize=5,
              error_kw={"ecolor": INK, "elinewidth": 1.2})
    for i, r in enumerate(held.itertuples()):
        ax[0].text(i, 0.04, f"{r.correct}/{r.n}", ha="center", color="white", fontsize=10, fontweight="bold")
    ax[0].set_ylim(0, 1.1); ax[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax[0].set_title("Accuracy (95% CI)")
    bars = ax[1].bar(x, held["severe"], color=cols, width=0.7); ax[1].bar_label(bars, padding=3, fontsize=11)
    ax[1].set_ylim(0, max(3, held["severe"].max() + 1)); ax[1].yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax[1].set_title("Severe errors (count)")
    bars = ax[2].bar(x, held["questions"], color=cols, width=0.7)
    ax[2].bar_label(bars, [f"{v:.2f}" for v in held["questions"]], padding=3, fontsize=10)
    ax[2].set_ylim(0, held["questions"].max() * 1.22); ax[2].set_title("Questions per interview")
    bars = ax[3].bar(x, held["reward"], color=cols, width=0.7); ax[3].axhline(0, color="#8c959f", lw=0.9)
    ax[3].bar_label(bars, [f"{v:+.2f}" for v in held["reward"]], padding=3, fontsize=10)
    lo, hi = min(0, held["reward"].min()), max(0, held["reward"].max()); pad = 0.22 * (hi - lo)
    ax[3].set_ylim(lo - pad, hi + pad); ax[3].set_title("Mean reward")
    for a in ax:
        a.set_xticks([])
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _policy_legend(fig, list(held["policy"]), y=1.0)
    _save(fig, out, "fig3_heldout", note)


def fig_offline(curves: pd.DataFrame, out: Path, note=""):
    names = {"fixed_rule": ("Fixed rule (agreement + verifier)", "#e8833a", "-"),
             "rule_material": ("Rule, material problems only", "#2e9e6a", "-"),
             "logistic": ("Logistic regression", "#8c6bd1", "-"),
             "dist_critic": ("Distributional critic", "#2463d1", "-"),
             "oracle": ("Oracle (upper bound)", INK, ":")}
    fig, a = plt.subplots(figsize=(6.8, 4.6))
    for m, (lab, col, ls) in names.items():
        c = curves[curves["method"] == m].sort_values("coverage")
        if len(c):
            a.step(c["coverage"], c["risk"], where="post", label=lab, color=col, ls=ls, lw=2)
    a.set_xlabel("Coverage (share automated)"); a.set_ylabel("Risk (error rate on automated cases)")
    a.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); a.yaxis.set_major_formatter(PercentFormatter(1.0))
    a.grid(axis="x", color=GRID); a.set_title("Offline deferral: risk vs. coverage (lower right is better)")
    a.legend(loc="upper left", fontsize=9.5)
    fig.tight_layout(); _save(fig, out, "fig4_offline_deferral", note)


def fig_tokens(ins: pd.DataFrame, out: Path, note=""):
    t = ins.dropna(subset=["tokens"]).reset_index(drop=True)
    if t.empty:
        return
    fig, a = plt.subplots(figsize=(7.5, 4))
    bars = a.bar(range(len(t)), t["tokens"] / 1000, color=[POLICY[p][1] for p in t["policy"]], width=0.7)
    a.bar_label(bars, [f"{v / 1000:.1f}k" for v in t["tokens"]], padding=3, fontsize=10)
    a.set_xticks([]); a.set_ylabel("Tokens per interview (thousands)")
    a.set_ylim(0, t["tokens"].max() / 1000 * 1.2); a.set_title("Token cost per interview (interviewer + patient)")
    fig.tight_layout(rect=(0, 0, 1, 0.84)); _policy_legend(fig, list(t["policy"]), y=1.0)
    _save(fig, out, "fig5_tokens", note)


# ------------------------------------------------------------------ main ----------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--labels-dir", default="results_mimic/demo")
    p.add_argument("--out")
    p.add_argument("--record-run", default="qwen_k3_v4")
    p.add_argument("--folds", type=int, default=2)
    a = p.parse_args()
    base = Path(a.labels_dir); out = Path(a.out) if a.out else base / "figures"; out.mkdir(parents=True, exist_ok=True)

    table, kpi = record_summary(base, a.record_run)
    if table is not None:
        fig_record(table, kpi, out, f"MIMIC-IV Demo, {kpi['n']} patients, Qwen3-8B. "
                                    "Development set: the agent was tuned on these patients.")
        table.to_csv(out / "record_agent.csv")
    f = base / "runs" / a.record_run / "offline_risk_coverage.csv"
    if f.exists():
        fig_offline(pd.read_csv(f), out, "Out-of-fold scores on the Demo run; only 3 errors, so the methods are close.")
    else:
        print(f"skip offline curves: {f} not found")

    ins, held = conversation_tables(
        base, {"free": "conv_free", "ask_all": "conv_ask_all", "voi": "conv_voi", "dfqi": "conv_dfqi"},
        {"dfqi": "heldout_distributional_fold{k}", "expected": "heldout_expected_fold{k}",
         "voi": "heldout_voi_fold{k}"}, a.folds)
    if len(ins):
        fig_conversation(ins, out, f"{int(ins['n'].max())} Demo scenarios, Qwen3-8B. The learned policy is "
                                   "evaluated in-sample here; held-out results are in fig3.")
        fig_tokens(ins, out); ins.to_csv(out / "conversation_in_sample.csv", index=False)
    if len(held):
        fig_heldout(held, out, "Patient-level 2-fold split: every policy is tested on patients it was not trained on. "
                               "VOI needs no training, so its spread across runs shows the LLM's run-to-run noise.")
        held.to_csv(out / "conversation_heldout.csv", index=False)
    print(f"Figures (PNG + PDF) and tables in {out}")


if __name__ == "__main__":
    main()
