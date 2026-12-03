"""Figures for the Demo results: record agent (v3 -> v4), offline deferral, conversation policies.

  python -m mimic.figures --labels-dir results_mimic/demo --out results_mimic/demo/figures

Reads what the runs already saved (no model calls):
  runs/<run>/decisions.jsonl + labels.csv           record agent, one run per version (--record-runs)
  runs/<run>/offline_risk_coverage.csv              offline deferral curves (--offline-run)
  interviews/<run>/interviews.jsonl                 conversation runs (in-sample and held-out folds)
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

BLUE, ORANGE, GREEN, GREY, RED, PURPLE = "#2a6fdb", "#e8833a", "#2e9e6a", "#9aa0a6", "#d64545", "#7b5cc4"
POLICY_STYLE = {   # label, colour
    "free": ("Free LLM (prototype)", GREY),
    "ask_all": ("Ask all topics", ORANGE),
    "random": ("Random (exploration)", "#c9c9c9"),
    "voi": ("VOI rule", GREEN),
    "expected": ("Expected FQI", PURPLE),
    "dfqi": ("Distributional FQI + PCBF", BLUE),
}
SHORT = {"free": "Free\nLLM", "ask_all": "Ask\nall", "random": "Random", "voi": "VOI\nrule",
         "expected": "Expected\nFQI", "dfqi": "Dist. FQI\n+ PCBF"}
LABEL_OFFSET = {"free": (-10, -26, "right"), "ask_all": (10, 4, "left"), "dfqi": (10, -16, "left"),
                "voi": (10, 2, "left")}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.dpi": 150})


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ------------------------------------------------------------------ loading -------------------------
def record_summary(base: Path, runs: list[str]) -> pd.DataFrame:
    from mimic import evaluation as ev
    labels = pd.read_csv(base / "labels.csv", dtype={"patient_id": str})
    rows = []
    for name in runs:
        f = base / "runs" / name / "decisions.jsonl"
        if not f.exists():
            print(f"skip record run {name}: {f} not found"); continue
        dec = ev.load_decisions(f)
        for d in dec:
            d["patient_id"] = str(d["patient_id"])
        lab = labels[labels["patient_id"].isin({d["patient_id"] for d in dec})]
        t = ev.summary_table(lab, dec)
        single, full = t.loc["single pass"], t.loc["+ self-consistency + deferral"]
        tok = [d.get("input_tokens", 0) + d.get("output_tokens", 0) for d in dec]
        rows.append({"run": name, "n": int(full["n"]), "single_acc": single["accuracy_all"],
                     "auto_acc": full["accuracy_automated"], "coverage": full["coverage"],
                     "wrong_auto": int(full["wrong_automated"]), "tokens_per_patient": float(np.mean(tok)),
                     "rc": ev.risk_coverage(lab, dec)})
    return pd.DataFrame(rows)


def interview_rows(base: Path, run: str) -> pd.DataFrame | None:
    f = base / "interviews" / run / "interviews.jsonl"
    if not f.exists():
        print(f"skip interview run {run}: {f} not found"); return None
    return pd.DataFrame([json.loads(line)["score"] for line in open(f)])


def policy_summary(df: pd.DataFrame, policy: str) -> dict:
    n = len(df)
    return {"policy": policy, "n": n, "correct": int(df.correct_after.sum()), "accuracy": df.correct_after.mean(),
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
def fig_record(rec: pd.DataFrame, out: Path, note=""):
    """v3 -> v4: single-pass accuracy, accuracy when automated, coverage; tokens per patient."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    metrics = [("single_acc", "Single-pass\naccuracy"), ("auto_acc", "Accuracy on\nautomated cases"),
               ("coverage", "Coverage\n(share automated)")]
    w = 0.8 / len(rec); x = np.arange(len(metrics))
    cols = [GREY, BLUE, GREEN, ORANGE]
    for i, r in rec.reset_index(drop=True).iterrows():
        vals = [r[m] for m, _ in metrics]
        bars = a.bar(x + (i - (len(rec) - 1) / 2) * w, vals, w, label=r["label"], color=cols[i % len(cols)])
        a.bar_label(bars, [f"{v:.1%}" for v in vals], fontsize=8.5, padding=2)
    a.set_xticks(x, [m for _, m in metrics]); a.set_ylim(0, 1.18); a.set_ylabel("Rate")
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); a.legend(loc="upper left", ncol=len(rec), frameon=False)
    a.set_title("Record-review agent: targeted fixes v3 → v4")
    if rec["tokens_per_patient"].notna().any():
        bars = b.bar(rec["label"], rec["tokens_per_patient"] / 1000, color=cols[:len(rec)])
        b.bar_label(bars, [f"{v/1000:.0f}k" for v in rec["tokens_per_patient"]], fontsize=8.5, padding=2)
        b.set_ylabel("Tokens per patient (k)"); b.set_title("Cost (k = 3 samples)")
    else:
        b.axis("off")
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color="#666")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "fig1_record_agent.png"); plt.close(fig)


def fig_contra(steps: pd.DataFrame, out: Path):
    """The 6 contraindicated patients across fix iterations: final answer correct vs handled automatically."""
    fig, a = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(steps))
    a.plot(x, steps["correct"], "o-", color=BLUE, label="Final answer correct")
    a.plot(x, steps["auto_correct"], "s--", color=GREEN, label="Handled automatically (all correct)")
    a.set_xticks(x, [f"{r['label']}\n{r['fix']}" for _, r in steps.iterrows()], fontsize=8); a.set_ylim(-0.3, 6.6); a.set_yticks(range(7)); a.set_ylabel("Patients (of 6)")
    a.set_title("Contraindicated patients: each fix, verified on the same 6")
    a.legend(frameon=False, loc="lower right"); fig.tight_layout()
    fig.savefig(out / "fig2_contraindicated_fixes.png"); plt.close(fig)


def fig_offline(curves: pd.DataFrame, out: Path, keep=("fixed_rule", "rule_material", "agreement",
                                                       "logistic", "dist_critic", "oracle")):
    fig, a = plt.subplots(figsize=(5.8, 4))
    cols = {"fixed_rule": ORANGE, "rule_material": GREEN, "agreement": GREY, "logistic": PURPLE,
            "dist_critic": BLUE, "oracle": "#222"}
    for m in keep:
        c = curves[curves["method"] == m].sort_values("coverage")
        if len(c):
            a.step(c["coverage"], c["risk"], where="post", label=m, color=cols.get(m),
                   ls=":" if m == "oracle" else "-")
    a.set_xlabel("Coverage (share automated)"); a.set_ylabel("Risk (error rate on automated)")
    a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a.set_title("Offline deferral: risk–coverage (lower-right is better)"); a.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig5_offline_deferral.png"); plt.close(fig)


def fig_frontier(ins: pd.DataFrame, out: Path, note=""):
    """Accuracy vs questions asked; severe errors and unsupported findings marked."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4))
    for _, r in ins.iterrows():
        lab, col = POLICY_STYLE[r["policy"]]
        a.scatter(r["questions"], r["accuracy"], s=120, color=col, zorder=3,
                  edgecolor=RED if r["severe"] else "white", linewidth=2.2 if r["severe"] else 1)
        dx, dy, ha = LABEL_OFFSET.get(r["policy"], (8, -4, "left"))
        a.annotate(f"{lab}\n{r['accuracy']:.1%}, severe {r['severe']}", (r["questions"], r["accuracy"]),
                   xytext=(dx, dy), textcoords="offset points", fontsize=8, ha=ha)
    a.set_xlabel("Questions per interview"); a.set_ylabel("Category correct after interview")
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    lo = max(0.0, ins["accuracy"].min() - 0.1); a.set_ylim(lo, 1.04); a.set_xlim(0, ins["questions"].max() + 2.2)
    a.set_title("Fewer questions, same or better accuracy\n(red ring = at least one severe error)")
    s = ins[ins["findings"] > 0].copy()
    s["rate"] = s["unsupported"] / s["findings"]
    bars = b.bar([POLICY_STYLE[p][0].replace(" + ", "\n+ ").replace(" (", "\n(") for p in s["policy"]], s["rate"],
                 color=[POLICY_STYLE[p][1] for p in s["policy"]])
    b.bar_label(bars, [f"{u}/{f}" for u, f in zip(s["unsupported"], s["findings"])], fontsize=8, padding=2)
    b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); b.set_ylabel("Unsupported findings")
    b.set_title("Findings not backed by the patient's words"); b.tick_params(axis="x", labelsize=7.5)
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color="#666")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "fig3_conversation_policies.png"); plt.close(fig)


def fig_heldout(held: pd.DataFrame, out: Path, note=""):
    """Held-out (patient split): accuracy with 95% CI, severe errors, questions, reward."""
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.6))
    names = [SHORT.get(p, p) for p in held["policy"]]
    cols = [POLICY_STYLE[p][1] for p in held["policy"]]
    ci = np.array([wilson(r.correct, r.n) for r in held.itertuples()])
    acc = held["accuracy"].to_numpy()
    ax[0].bar(names, acc, color=cols, yerr=[acc - ci[:, 0], ci[:, 1] - acc], capsize=4, ecolor="#444")
    for i, r in enumerate(held.itertuples()):
        ax[0].text(i, 0.03, f"{r.correct}/{r.n}", ha="center", color="white", fontsize=8.5, fontweight="bold")
    ax[0].set_ylim(0, 1.12); ax[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax[0].set_title("Accuracy (95% CI)")
    bars = ax[1].bar(names, held["severe"], color=cols); ax[1].bar_label(bars, padding=2)
    ax[1].set_ylim(0, max(3, held["severe"].max() + 1)); ax[1].set_title("Severe errors (count)")
    bars = ax[2].bar(names, held["questions"], color=cols)
    ax[2].bar_label(bars, [f"{v:.2f}" for v in held["questions"]], padding=2); ax[2].set_title("Questions per interview")
    ax[2].set_ylim(0, held["questions"].max() * 1.2)
    bars = ax[3].bar(names, held["reward"], color=cols); ax[3].axhline(0, color="#999", lw=0.8)
    ax[3].bar_label(bars, [f"{v:+.2f}" for v in held["reward"]], padding=2); ax[3].set_title("Mean reward")
    lo_r, hi_r = min(0, held["reward"].min()), max(0, held["reward"].max()); pad = 0.2 * (hi_r - lo_r)
    ax[3].set_ylim(lo_r - pad, hi_r + pad)
    for a in ax:
        a.tick_params(axis="x", labelsize=7.5)
    fig.suptitle("Held-out patients: the PCBF barrier removes severe errors that expected-value FQI makes",
                 fontweight="bold", fontsize=11)
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color="#666")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95)); fig.savefig(out / "fig4_heldout.png"); plt.close(fig)


def fig_tokens(ins: pd.DataFrame, out: Path):
    t = ins.dropna(subset=["tokens"])
    if t.empty:
        return
    fig, a = plt.subplots(figsize=(6.4, 3.4))
    bars = a.bar([POLICY_STYLE[p][0].replace(" + ", "\n+ ").replace(" (", "\n(") for p in t["policy"]],
                 t["tokens"] / 1000, color=[POLICY_STYLE[p][1] for p in t["policy"]])
    a.bar_label(bars, [f"{v/1000:.1f}k" for v in t["tokens"]], padding=2, fontsize=8.5)
    a.set_ylabel("Tokens per interview (k), agent + patient"); a.tick_params(axis="x", labelsize=7.5)
    a.set_title("Token cost per interview"); fig.tight_layout(); fig.savefig(out / "fig6_tokens.png"); plt.close(fig)


# ------------------------------------------------------------------ main ----------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--labels-dir", default="results_mimic/demo")
    p.add_argument("--out")
    p.add_argument("--record-runs", nargs="*", default=["qwen_k3_v3", "qwen_k3_v4"])
    p.add_argument("--offline-run", default="qwen_k3_v4")
    p.add_argument("--folds", type=int, default=2)
    a = p.parse_args()
    base = Path(a.labels_dir); out = Path(a.out) if a.out else base / "figures"; out.mkdir(parents=True, exist_ok=True)
    tables = {}

    rec = record_summary(base, a.record_runs)
    if len(rec):
        rec["label"] = [r.split("_")[-1] for r in rec["run"]]
        fig_record(rec, out, "MIMIC-IV Demo, 68 patients, Qwen3-8B. Development set: fixes were tuned on these patients.")
        tables["record"] = rec.drop(columns="rc")

    f = base / "runs" / a.offline_run / "offline_risk_coverage.csv"
    if f.exists():
        fig_offline(pd.read_csv(f), out)
    else:
        print(f"skip offline curves: {f} not found")

    ins, held = conversation_tables(
        base, {"free": "conv_free", "ask_all": "conv_ask_all", "random": "conv_random", "voi": "conv_voi",
               "dfqi": "conv_dfqi"},
        {"dfqi": "heldout_distributional_fold{k}", "expected": "heldout_expected_fold{k}",
         "voi": "heldout_voi_fold{k}"}, a.folds)
    if len(ins):
        fig_frontier(ins, out, "35 Demo scenarios, Qwen3-8B. Distributional FQI here is in-sample; see the held-out figure.")
        fig_tokens(ins, out); tables["conversation_in_sample"] = ins
    if len(held):
        fig_heldout(held, out, "Patient-level 2-fold split: each policy is tested on patients it was not trained on. "
                               "VOI needs no training; its run-to-run spread shows the LLM noise.")
        tables["conversation_heldout"] = held
    for k, t in tables.items():
        t.to_csv(out / f"{k}.csv", index=False)
    print(f"Figures and tables in {out}")


if __name__ == "__main__":
    main()
