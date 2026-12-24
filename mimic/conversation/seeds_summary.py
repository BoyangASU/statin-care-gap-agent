"""Means and 95% confidence intervals over seeds for the repeated conversation experiments (conv_seeds.sh).

  python -m mimic.conversation.seeds_summary --labels-dir results_mimic/demo

Reads <labels-dir>/interviews/seeds/s<seed>/<run>/interviews.jsonl (no model calls) and writes to
<labels-dir>/interviews/seeds/:
  by_seed.csv     one row per (setting, method, seed): accuracy, severe errors, wrong changes, questions, ...
  summary.csv     per (setting, method): mean over seeds with a 95% t-interval, and pooled totals
  paired.csv      paired comparisons on the same seeds (ours vs each other method): mean difference with a
                  95% t-interval and an exact two-sided sign-flip permutation p-value
  summary.md      the same tables as Markdown, for the paper and the thread
  fig12_seeds     accuracy / severe errors / questions per method with 95% CIs, one dot per seed (PNG + PDF)
Only seeds where every run of a method is present count for that method; partial results are fine.
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from mimic.datasets import default_labels_dir

# setting -> method -> runs pooled into one evaluation of all 35 scenarios
SETTINGS = {
    "plain_heldout": {
        "free": ["free"], "ask_all": ["ask_all"], "voi": ["voi"],
        "expected": ["heldout_expected_fold0", "heldout_expected_fold1"],
        "nobarrier": ["heldout_nobarrier_fold0", "heldout_nobarrier_fold1"],
        "dfqi": ["heldout_dist_fold0", "heldout_dist_fold1"],
    },
    "plain_insample": {"expected": ["insample_expected"], "dfqi": ["insample_dist"]},
    "confirm_heldout": {   # plain patients, with the confirm action
        "voi_confirm": ["c_voi_confirm"],
        "expected": ["c_heldout_expected_fold0", "c_heldout_expected_fold1"],
        "nobarrier": ["c_heldout_nobarrier_fold0", "c_heldout_nobarrier_fold1"],
        "dfqi": ["c_heldout_dist_fold0", "c_heldout_dist_fold1"],
    },
    "datasize": {        # policy trained on the first R random episodes per scenario (log of 20 per scenario)
        **{f"rep{m}": [f"ds_rep{m}_fold0", f"ds_rep{m}_fold1"] for m in (2, 5, 10, 20, 30, 50)},
        "voi": ["voi"],
    },
    "eps_sweep": {
        **{f"eps{e}": [f"heldout_eps{e}_fold0", f"heldout_eps{e}_fold1"] for e in ("0.01", "0.2", "0.5")},
        "eps0.05": ["heldout_dist_fold0", "heldout_dist_fold1"],
        "eps1.0": ["heldout_nobarrier_fold0", "heldout_nobarrier_fold1"],
    },
    "hard2_heldout": {   # faithful harder patient (patient.HARD_RULES_V2)
        "free": ["hard2_free"], "ask_all": ["hard2_ask_all"], "voi": ["hard2_voi"],
        "expected": ["hard2_expected_fold0", "hard2_expected_fold1"],
        "transfer": ["hard2_transfer_fold0", "hard2_transfer_fold1"],
        "dfqi": ["hard2_dist_fold0", "hard2_dist_fold1"],
    },
    "hard_heldout": {
        "free": ["hard_free"], "ask_all": ["hard_ask_all"], "voi": ["hard_voi"],
        "expected": ["hard_expected_fold0", "hard_expected_fold1"],
        "transfer": ["hard_transfer_fold0", "hard_transfer_fold1"],
        "dfqi": ["hard_dist_fold0", "hard_dist_fold1"],
    },
}
METRICS = {   # column -> (label, is a rate)
    "accuracy": ("Accuracy", True), "severe": ("Severe errors / 35", False),
    "wrong_changes": ("Wrong changes / 35", False), "questions": ("Questions", False),
    "unsupported_rate": ("Unsupported findings", True), "reward": ("Mean reward", False),
}
# two-sided 97.5% t quantiles, df = 1..30 (above 30: normal)
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
        2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
        2.045, 2.042]


def t_ci(x):
    """Mean and 95% t-interval half-width of the values x (half-width 0 for a single value)."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), 0.0
    t = T975[len(x) - 2] if len(x) - 1 <= 30 else 1.96
    return float(x.mean()), float(t * x.std(ddof=1) / np.sqrt(len(x)))


def sign_flip_p(d, max_exact=16, n_mc=20000, seed=0):
    """Two-sided p-value of mean(d) = 0 under random sign flips (exact for up to max_exact pairs)."""
    d = np.asarray(d, float)
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    if len(d) <= max_exact:
        signs = np.array(list(product([1, -1], repeat=len(d))))
    else:
        signs = np.random.default_rng(seed).choice([1, -1], size=(n_mc, len(d)))
    return float(np.mean(np.abs((signs * d).mean(1)) >= obs - 1e-12))


def load_runs(seed_dir: Path, runs: list[str]):
    rows = []
    for r in runs:
        f = seed_dir / r / "interviews.jsonl"
        if not (seed_dir / r / "summary.json").exists() or not f.exists():
            return None
        rows += [json.loads(line)["score"] for line in open(f)]
    return pd.DataFrame(rows)


def metrics(df: pd.DataFrame) -> dict:
    return {"n": len(df), "accuracy": df.correct_after.mean(), "severe": int(df.severe_after.sum()),
            "wrong_changes": int(df.wrong_changes.sum()), "questions": df.questions.mean(),
            "unsupported": int(df.unsupported_findings.sum()), "findings": int(df.findings.sum()),
            "unsupported_rate": df.unsupported_findings.sum() / max(1, df.findings.sum()),
            "reward": df.reward.mean(), "tokens": df["tokens"].mean()}


def by_seed(base: Path) -> pd.DataFrame:
    out = []
    for sd in sorted(base.glob("s*"), key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else 1e9):
        if not sd.name[1:].isdigit():
            continue
        for setting, methods in SETTINGS.items():
            for m, runs in methods.items():
                df = load_runs(sd, runs)
                if df is not None and len(df):
                    out.append({"setting": setting, "method": m, "seed": int(sd.name[1:]), **metrics(df)})
    return pd.DataFrame(out)


def summarize(bs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (setting, m), g in bs.groupby(["setting", "method"], sort=False):
        r = {"setting": setting, "method": m, "seeds": len(g), "episodes": int(g.n.sum()),
             "severe_total": int(g.severe.sum()), "seeds_with_severe": int((g.severe > 0).sum()),
             "wrong_total": int(g.wrong_changes.sum())}
        for c in METRICS:
            r[c], r[c + "_ci"] = t_ci(g[c])
        r["tokens"] = g.tokens.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def paired(bs: pd.DataFrame, ours: dict) -> pd.DataFrame:
    rows = []
    for setting, ref in ours.items():
        a = bs[(bs.setting == setting) & (bs.method == ref)].set_index("seed")
        for m in bs[bs.setting == setting].method.unique():
            if m == ref or m in ("free", "ask_all"):     # compare with the methods that matter for the claims
                continue
            b = bs[(bs.setting == setting) & (bs.method == m)].set_index("seed")
            common = a.index.intersection(b.index)
            if len(common) == 0:
                continue
            for c in ("accuracy", "severe", "wrong_changes", "questions"):
                d = (a.loc[common, c] - b.loc[common, c]).to_numpy(float)
                mean, h = t_ci(d)
                rows.append({"setting": setting, "ours": ref, "vs": m, "metric": c, "seeds": len(common),
                             "diff": mean, "ci_low": mean - h, "ci_high": mean + h,
                             "ours_better_seeds": int((d > 0).sum() if c == "accuracy" else (d < 0).sum()),
                             "ties": int((d == 0).sum()), "p_sign_flip": sign_flip_p(d)})
    return pd.DataFrame(rows)


def _fmt(v, h, rate):
    return f"{v:.1%} ± {h:.1%}" if rate else f"{v:.2f} ± {h:.2f}"


def markdown(sm: pd.DataFrame, pr: pd.DataFrame) -> str:
    from mimic.figures import POLICY
    out = ["Mean ± 95% t-interval half-width over seeds; each seed = new exploration log, new learned policy, "
           "new LLM run on the same 35 scenarios.\n"]
    for setting in sm.setting.unique():
        g = sm[sm.setting == setting]
        out += [f"\n### {setting}\n", "| Method | Seeds | Accuracy | Severe / 35 | Severe total (seeds with any) "
                "| Wrong changes / 35 | Questions | Unsupported |", "|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            out.append(f"| {POLICY.get(r.method, (r.method,))[0]} | {r.seeds} | {_fmt(r.accuracy, r.accuracy_ci, 1)} "
                       f"| {_fmt(r.severe, r.severe_ci, 0)} | {r.severe_total} ({r.seeds_with_severe}) "
                       f"| {_fmt(r.wrong_changes, r.wrong_changes_ci, 0)} | {_fmt(r.questions, r.questions_ci, 0)} "
                       f"| {_fmt(r.unsupported_rate, r.unsupported_rate_ci, 1)} |")
    if len(pr):
        out += ["\n### Paired differences (ours minus other, same seeds)\n",
                "| Setting | vs | Metric | Seeds | Mean diff [95% CI] | Ours better / ties | p (sign flip) |",
                "|---|---|---|---|---|---|---|"]
        for _, r in pr.iterrows():
            pct = r.metric == "accuracy"
            f = (lambda x: f"{x:+.1%}") if pct else (lambda x: f"{x:+.2f}")
            out.append(f"| {r.setting} | {r.vs} | {r.metric} | {r.seeds} | {f(r['diff'])} [{f(r.ci_low)}, "
                       f"{f(r.ci_high)}] | {r.ours_better_seeds} / {r.ties} | {r.p_sign_flip:.3f} |")
    return "\n".join(out) + "\n"


def _seeds(g):
    lo, hi = int(g.seeds.min()), int(g.seeds.max())
    return f"{lo} seeds" if lo == hi else f"{lo}-{hi} seeds"


def figure(bs: pd.DataFrame, sm: pd.DataFrame, out: Path):
    from matplotlib.ticker import PercentFormatter

    from mimic.figures import INK, POLICY, _policy_legend, _save, plt
    settings = [s for s in ("plain_heldout", "hard_heldout", "hard2_heldout") if s in set(sm.setting)]
    if not settings:
        return
    cols = [("accuracy", "Accuracy", True), ("severe", "Severe errors per 35 interviews", False),
            ("questions", "Questions per interview", False)]
    fig, ax = plt.subplots(len(settings), 3, figsize=(15, 4.3 * len(settings)), squeeze=False)
    keys = []
    for i, setting in enumerate(settings):
        g = sm[sm.setting == setting]
        order = [k for k in POLICY if k in set(g.method)]
        keys += [k for k in order if k not in keys]
        for j, (c, title, pct) in enumerate(cols):
            a = ax[i][j]
            for x, k in enumerate(order):
                r = g[g.method == k].iloc[0]
                a.bar(x, r[c], color=POLICY[k][1], width=0.68, yerr=r[c + "_ci"], capsize=5,
                      error_kw={"ecolor": INK, "elinewidth": 1.2})
                v = bs[(bs.setting == setting) & (bs.method == k)][c].to_numpy()
                a.scatter(x + np.linspace(-0.15, 0.15, len(v)), v, s=13, color=INK, zorder=4, alpha=0.75)
            a.set_xticks(range(len(order)), [""] * len(order)); a.tick_params(axis="x", length=0)
            a.set_title(f"{title}\n{ {'plain_heldout': 'plain', 'hard_heldout': 'harder', 'hard2_heldout': 'harder (faithful)'}[setting] } patients, held-out "
                        f"({_seeds(g)})")
            if pct:
                a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); a.set_ylim(0, 1.05)
            else:
                a.set_ylim(bottom=0)     # counts cannot be negative; the interval is clipped at 0
    fig.tight_layout(rect=(0, 0, 1, 0.9 if len(settings) == 1 else 0.94))
    _policy_legend(fig, keys, y=1.02)
    _save(fig, out, "fig12_seeds", "Bars: mean over seeds with 95% t-interval. Dots: one seed (new exploration "
          "log, new learned policy, new LLM run). Same 35 Demo scenarios, patient-level 2-fold held-out.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default=default_labels_dir())
    ap.add_argument("--tag", default="seeds", help="seeds_scripted for the dry run without a GPU")
    a = ap.parse_args()
    base = Path(a.labels_dir) / "interviews" / a.tag
    bs = by_seed(base)
    if bs.empty:
        raise SystemExit(f"no finished seed runs under {base}")
    sm = summarize(bs)
    pr = paired(bs, {"plain_heldout": "dfqi", "plain_insample": "dfqi", "hard_heldout": "dfqi",
                     "confirm_heldout": "dfqi", "hard2_heldout": "dfqi", "datasize": "rep20",
                     "eps_sweep": "eps0.05"})
    bs.to_csv(base / "by_seed.csv", index=False); sm.to_csv(base / "summary.csv", index=False)
    pr.to_csv(base / "paired.csv", index=False)
    md = markdown(sm, pr)
    (base / "summary.md").write_text(md)
    figure(bs, sm, base)
    print(md)
    print(f"Saved by_seed.csv, summary.csv, paired.csv, summary.md, fig12_seeds.png/pdf to {base}")


if __name__ == "__main__":
    main()
