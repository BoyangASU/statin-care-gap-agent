"""Figures for the Demo results: record agent (frozen v4), offline deferral, conversation policies and ablations.

  python -m mimic.figures --labels-dir results_mimic/demo

Reads what the runs already saved (no model calls) and writes PNG + PDF to <labels-dir>/figures/:
  fig1_record_agent       runs/<record-run>/decisions.jsonl + labels.csv (pipeline stages of the v4 agent)
  fig2_conversation       interviews/conv_*/interviews.jsonl (all policies, same 35 scenarios)
  fig3_heldout            interviews/heldout_*_fold{k}/interviews.jsonl (patient split, pooled over folds)
  fig4_offline_deferral   runs/<record-run>/offline_risk_coverage.csv (from mimic.offline.baselines)
  fig5_tokens             token cost per interview, from the conversation runs
  fig6_eps_sweep          PCBF barrier sweep (LLM and scripted)            from conv_experiments.sh
  fig7_ablation           no barrier / no VOI feature / expected-value FQI  from conv_experiments.sh
  fig8_data_size          training data size                                from conv_experiments.sh
  fig9_hard_patients      plain vs harder simulated patients                from conv_experiments.sh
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

from mimic.datasets import default_labels_dir

INK, MUTED, GRID, RED = "#1f2328", "#6e7781", "#e6e8eb", "#cf222e"
POLICY = {   # key: (legend name, colour), in legend order
    "free": ("Free LLM interviewer (prototype)", "#9aa0a6"),
    "ask_all": ("Ask every topic", "#e8833a"),
    "voi": ("Value-of-information rule", "#2e9e6a"),
    "expected": ("Expected-value FQI (stop check only)", "#8c6bd1"),
    "dfqi": ("Distributional FQI + PCBF (ours)", "#2463d1"),
    "nobarrier": ("Distributional FQI, no barrier (ε = 1)", "#7fa7e8"),
    "norel": ("Ours without the VOI feature (relevant_left)", "#1a3f86"),
    "transfer": ("Ours, trained on plain patients", "#9db8e6"),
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


def fig_compare(groups: list, out: Path, name: str, title: str, note=""):
    """Held-out comparison, 4 panels. groups = [(policy key, [pooled run DataFrame, ...])]; with several runs
    (repeats) the bar is their mean and the dots show each run, so the spread is the LLM's run-to-run noise."""
    groups = [(k, runs) for k, runs in groups if runs]
    if not groups:
        return
    fig, ax = plt.subplots(1, 4, figsize=(max(13, 2.6 * len(groups) + 5), 4.2))
    keys = [k for k, _ in groups]; cols = [POLICY[k][1] for k in keys]; x = np.arange(len(groups))
    per = [[policy_summary(d, k) for d in runs] for k, runs in groups]
    tot = [(sum(r["correct"] for r in rs), sum(r["n"] for r in rs)) for rs in per]

    acc = np.array([c / n for c, n in tot]); ci = np.array([wilson(c, n) for c, n in tot])
    ax[0].bar(x, acc, color=cols, width=0.7, yerr=[acc - ci[:, 0], ci[:, 1] - acc], capsize=5,
              error_kw={"ecolor": INK, "elinewidth": 1.2})
    for i, (c, n) in enumerate(tot):
        ax[0].text(i, 0.04, f"{c}/{n}", ha="center", color="white", fontsize=9.5, fontweight="bold")
    ax[0].set_ylim(0, 1.1); ax[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax[0].set_title("Accuracy (95% CI)")
    for a, metric, title_, fmt in ((ax[1], "severe", "Severe errors per run", "{:.1f}"),
                                   (ax[2], "questions", "Questions per interview", "{:.2f}"),
                                   (ax[3], "reward", "Mean reward", "{:+.2f}")):
        vals = [[r[metric] for r in rs] for rs in per]; mean = np.array([np.mean(v) for v in vals])
        bars = a.bar(x, mean, color=cols, width=0.7)
        a.bar_label(bars, [fmt.format(m) if metric != "severe" or len(v) > 1 else f"{int(m)}"
                           for m, v in zip(mean, vals)], padding=3, fontsize=10)
        if any(len(v) > 1 for v in vals):
            for i, v in enumerate(vals):
                a.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=16, color=INK, zorder=4)
        lo, hi = min(0, min(map(min, vals))), max(0, max(map(max, vals)))
        pad = 0.25 * (hi - lo) if hi > lo else 1
        a.set_ylim(lo - (pad if lo < 0 else 0), hi + pad); a.set_title(title_)
        if metric == "reward":
            a.axhline(0, color="#8c959f", lw=0.9)
        if metric == "severe":
            a.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    for a in ax:
        a.set_xticks([])
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13.5)
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    extra = [Line2D([], [], marker="o", ls="", color=INK, markersize=4, label="One run")] \
        if any(len(r) > 1 for _, r in groups) else []
    _policy_legend(fig, keys, y=0.95, extra=extra)
    _save(fig, out, name, note)


def fig_eps(llm: pd.DataFrame, scripted: pd.DataFrame, out: Path, note=""):
    """PCBF barrier sweep: severe errors, accuracy and questions as eps grows (eps = 1: no barrier)."""
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for df, lab, ls, mk in ((llm, "Qwen3-8B patient and speaker", "-", "o"),
                            (scripted, "Scripted patient (no LLM noise)", "--", "s")):
        if df is None or df.empty:
            continue
        df = df.sort_values("eps")
        for a, m in zip(ax, ("severe", "accuracy", "questions")):
            a.plot(df["eps"], df[m], ls=ls, marker=mk, color=POLICY["dfqi"][1], lw=2, ms=7, label=lab)
    for a, t in zip(ax, ("Severe errors (held-out, pooled)", "Accuracy", "Questions per interview")):
        a.set_xscale("log"); a.set_xlabel("Barrier threshold ε on P(severe)  (1 = no barrier)"); a.set_title(t)
        a.grid(axis="x", color=GRID)
    ax[0].yaxis.set_major_locator(plt.MaxNLocator(integer=True)); ax[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=10)
    _save(fig, out, "fig6_eps_sweep", note)


def fig_datasize(df: pd.DataFrame, out: Path, note=""):
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    df = df.sort_values("episodes")
    for a, m, t in zip(ax, ("accuracy", "severe", "questions"),
                       ("Accuracy", "Severe errors", "Questions per interview")):
        a.plot(df["episodes"], df[m], "o-", color=POLICY["dfqi"][1], lw=2, ms=7, label=POLICY["dfqi"][0])
        a.set_xlabel("Random episodes per scenario used for training"); a.set_title(t)
        a.set_xticks(df["episodes"]); a.grid(axis="x", color=GRID)
    ax[0].yaxis.set_major_formatter(PercentFormatter(1.0)); ax[1].yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=10)
    _save(fig, out, "fig8_data_size", note)


def fig_hard(plain: dict, hard: dict, out: Path, note=""):
    """Same policies on plain and on harder (chatty, self-correcting) patients."""
    keys = [k for k in POLICY if k in hard]
    if not keys:
        return
    fig, ax = plt.subplots(1, 4, figsize=(14, 4.2))
    x = np.arange(len(keys)); w = 0.38
    for a, metric, t in zip(ax, ("accuracy", "severe", "unsupported_rate", "questions"),
                            ("Accuracy", "Severe errors", "Unsupported findings", "Questions per interview")):
        for j, (d, hatch, alpha) in enumerate(((plain, "", 1.0), (hard, "///", 0.85))):
            vals = [d[k][metric] if k in d else np.nan for k in keys]
            bars = a.bar(x + (j - 0.5) * w, vals, w * 0.95, color=[POLICY[k][1] for k in keys], hatch=hatch,
                         alpha=alpha, edgecolor="white")
            if metric == "severe":     # counts only; the other values are in hard_patients.csv
                a.bar_label(bars, ["" if np.isnan(v) else f"{int(v)}" for v in vals], padding=2, fontsize=9)
        a.set_xticks([]); a.set_title(t)
        if metric in ("accuracy", "unsupported_rate"):
            a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        if metric == "accuracy":
            a.set_ylim(0, 1.05)
        if metric == "unsupported_rate":
            a.set_ylim(0, max(0.05, a.get_ylim()[1]))
        if metric == "severe":
            a.yaxis.set_major_locator(plt.MaxNLocator(integer=True)); a.set_ylim(0, a.get_ylim()[1] * 1.15 + 0.5)
    fig.suptitle("Harder patients: chatty answers, distracting numbers, self-corrections", x=0.01, ha="left",
                 fontweight="bold", fontsize=13.5)
    fig.tight_layout(rect=(0, 0, 1, 0.78))
    style = [Patch(facecolor="#8c959f", label="Plain patient"),
             Patch(facecolor="#8c959f", hatch="///", edgecolor="white", label="Hard patient")]
    _policy_legend(fig, keys, y=0.92, extra=style)
    _save(fig, out, "fig9_hard_patients", note)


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
def pooled(base: Path, prefix: str, folds: int, suffix: str = ""):
    """One held-out run: the folds of <prefix>_fold<k><suffix> pooled, or None if any fold is missing."""
    parts = [interview_rows(base, f"{prefix}_fold{k}{suffix}") for k in range(folds)]
    return None if any(p is None for p in parts) else pd.concat(parts, ignore_index=True)


def repeats(base, prefix, folds):
    return [d for suf in ("", "_r1", "_r2") if (d := pooled(base, prefix, folds, suf)) is not None]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--labels-dir", default=default_labels_dir())
    p.add_argument("--out")
    p.add_argument("--record-run", default="qwen_k3_v4")
    p.add_argument("--folds", type=int, default=2)
    a = p.parse_args()
    base = Path(a.labels_dir); out = Path(a.out) if a.out else base / "figures"; out.mkdir(parents=True, exist_ok=True)
    F = a.folds
    split = ("Patient-level 2-fold split: every policy is tested on patients it was not trained on. "
             "35 Demo scenarios, Qwen3-8B.")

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

    ins = pd.DataFrame([policy_summary(d, k) for k, r in
                        {"free": "conv_free", "ask_all": "conv_ask_all", "voi": "conv_voi", "dfqi": "conv_dfqi"}.items()
                        if (d := interview_rows(base, r)) is not None])
    if len(ins):
        fig_conversation(ins, out, f"{int(ins['n'].max())} Demo scenarios, Qwen3-8B. The learned policy is "
                                   "evaluated in-sample here; held-out results are in fig3.")
        fig_tokens(ins, out); ins.to_csv(out / "conversation_in_sample.csv", index=False)

    main_groups = [("dfqi", repeats(base, "heldout_distributional", F)),
                   ("expected", repeats(base, "heldout_expected", F)), ("voi", repeats(base, "heldout_voi", F))]
    fig_compare(main_groups, out, "fig3_heldout", "Held-out patients: the risk-aware policy makes no severe errors", split +
                " Dots: repeated runs; VOI needs no training, so its spread is the LLM's run-to-run noise.")
    abl = [("dfqi", repeats(base, "heldout_distributional", F)),
           ("nobarrier", [d] if (d := pooled(base, "heldout_eps1.0", F)) is not None else []),
           ("norel", [d] if (d := pooled(base, "heldout_norel", F)) is not None else []),
           ("expected", repeats(base, "heldout_expected", F))]
    if any(r for k, r in abl if k in ("nobarrier", "norel")):
        fig_compare(abl, out, "fig7_ablation", "Ablation: what each part of the learned policy contributes", split)

    def eps_table(prefix_of):
        rows = []
        for e in (0.01, 0.05, 0.1, 0.2, 0.5, 1.0):
            d = pooled(base, prefix_of(e), F)
            if d is not None:
                rows.append({"eps": e, **policy_summary(d, "dfqi")})
        return pd.DataFrame(rows)
    llm = eps_table(lambda e: "heldout_distributional" if e == 0.05 else f"heldout_eps{e}")
    scr = eps_table(lambda e: f"scripted_eps{e}")
    if len(llm) > 1 or len(scr) > 1:
        fig_eps(llm, scr, out, split + " ε = 0.05 is the default used elsewhere.")
        pd.concat([llm.assign(patient="llm"), scr.assign(patient="scripted")]).to_csv(out / "eps_sweep.csv", index=False)

    ds = [{"episodes": m, **policy_summary(d, "dfqi")} for m in (1, 2, 3, 5)
          if (d := pooled(base, "heldout_distributional" if m == 5 else f"heldout_rep{m}", F)) is not None]
    if len(ds) > 1:
        fig_datasize(pd.DataFrame(ds), out, split); pd.DataFrame(ds).to_csv(out / "data_size.csv", index=False)

    def summ(d, k):
        r = policy_summary(d, k); r["unsupported_rate"] = r["unsupported"] / max(r["findings"], 1); return r
    hard_runs = {"free": interview_rows(base, "hard_free"), "ask_all": interview_rows(base, "hard_ask_all"),
                 "voi": pooled(base, "heldout_hard_voi", F), "expected": pooled(base, "heldout_hard_expected", F),
                 "dfqi": pooled(base, "heldout_hard_distributional", F),
                 "transfer": pooled(base, "heldout_hard_plain", F)}
    hard = {k: summ(d, k) for k, d in hard_runs.items() if d is not None}
    if hard:
        plain_runs = {"free": interview_rows(base, "conv_free"), "ask_all": interview_rows(base, "conv_ask_all"),
                      "voi": pooled(base, "heldout_voi", F), "expected": pooled(base, "heldout_expected", F),
                      "dfqi": pooled(base, "heldout_distributional", F),
                      "transfer": pooled(base, "heldout_distributional", F)}
        plain = {k: summ(d, k) for k, d in plain_runs.items() if d is not None}
        fig_hard(plain, hard, out, "35 Demo scenarios, Qwen3-8B; learned policies held-out. 'Trained on plain "
                                   "patients' is tested on hard patients without retraining (its plain bar = ours).")
        pd.DataFrame(list(hard.values())).to_csv(out / "hard_patients.csv", index=False)
    print(f"Figures (PNG + PDF) and tables in {out}")


if __name__ == "__main__":
    main()
