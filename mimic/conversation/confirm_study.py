"""Does a "confirm" action give the risk-aware policy something useful to do? (CPU only, no LLM)

Same setting as noise_study: scripted patient and speaker, extraction wrong with probability rho, 35 Demo
scenarios, random exploration logs (5 episodes per scenario), patient-level 2-fold held-out evaluation.
The only change is the action set: the policy may also re-ask a topic whose answer changed the record
(policy.PolicyInterviewer(confirm=True)). The second reading has its own, independent noise. If the two
readings disagree, the field goes back to the record value and the conflict is escalated.

  python -m mimic.conversation.confirm_study --labels-dir results_mimic/demo --seeds 30
  -> <labels-dir>/confirm_study/confirm.csv, eps.csv and fig13_confirm (PNG + PDF)

Methods (all at the same rho for training and test):
  voi                  hand rule, no confirm (reference)
  voi_confirm          hand rule: confirm every answer that changed the record, then VOI
  dfqi                 distributional FQI + PCBF, no confirm (the paper's method)
  expected_c           expected-value FQI with the confirm action
  dist_nobarrier_c     distributional FQI with the confirm action, eps = 1 (no barrier)
  dfqi_c               distributional FQI + PCBF with the confirm action (eps = 0.05)
eps part: barrier sweep with the confirm action at rho = 0.2 (does the barrier now matter?).
"""
from __future__ import annotations

import argparse
import random
import time
import zlib
from pathlib import Path

import pandas as pd

from .evaluate import score
from .noise_study import NoisySpeaker, _Policy
from .offline_q import fit
from .patient import ScriptedPatient
from .policy import VOI, PolicyInterviewer, RandomPolicy, VOIConfirm
from .scenarios import build, fold_of
from mimic.datasets import default_labels_dir

METHODS = {   # name: (kind, rule class | (method, eps), confirm action available)
    "voi": ("rule", VOI, False),
    "voi_confirm": ("rule", VOIConfirm, True),
    "dfqi": ("fit", ("distributional", 0.05), False),
    "expected_c": ("fit", ("expected", None), True),
    "dist_nobarrier_c": ("fit", ("distributional", 1.0), True),
    "dfqi_c": ("fit", ("distributional", 0.05), True),
}


def run_episodes(policy, scenarios, rho, seed, confirm, repeats=1, log=False):
    rows, steps = [], []
    for s in scenarios:
        for rep in range(repeats):
            rng = random.Random(zlib.crc32(repr((seed, s.sid, rep, rho)).encode()))
            agent = PolicyInterviewer(policy, NoisySpeaker(rho, rng), seed=rng.randrange(10**9), confirm=confirm)
            r = agent.interview(s, ScriptedPatient())
            sc = score(s, r)
            rows.append(sc)
            if log:
                for t, st in enumerate(r["steps"]):
                    steps.append({"sid": sc["sid"], "repeat": rep, "t": t, "action": st["action"],
                                  "episode_reward": sc["reward"], "correct_after": sc["correct_after"],
                                  **st["state"]})
    return rows, steps


def metrics(rows):
    df = pd.DataFrame(rows)
    return {"n": len(df), "accuracy": df.correct_after.mean(), "severe_rate": df.severe_after.mean(),
            "wrong_change_rate": (df.wrong_changes > 0).mean(), "questions": df.questions.mean(),
            "confirms": df.confirms.mean(), "conflicts": df.conflicts.mean(), "reward": df.reward.mean()}


def heldout(scen, logs, rho, seed, methods, eval_repeats):
    """logs: {confirm: steps DataFrame}. Train on one fold, test on the other, pool."""
    rows = {m: [] for m in methods}
    for k in (0, 1):
        test = [s for s in scen if fold_of(s.patient_id, 2) == k]
        cache = {}
        for m, (kind, spec, confirm) in methods.items():
            if kind == "rule":
                pol = spec()
            else:
                method, eps = spec
                key = (method, eps, confirm)
                if key not in cache:
                    lg = logs[confirm]
                    train = lg[[fold_of(x, 2) != k for x in lg["sid"]]]
                    kw = {"eps_severe": eps} if method == "distributional" else {}
                    cache[key] = fit(train, method=method, **kw)
                pol = _Policy(cache[key], eps if method == "distributional" else None)
            rows[m] += run_episodes(pol, test, rho, seed * 7919 + k, confirm, eval_repeats)[0]
    return {m: metrics(r) for m, r in rows.items()}


def figure(df: pd.DataFrame, eps: pd.DataFrame, out: Path):
    from matplotlib.ticker import PercentFormatter

    from mimic.figures import POLICY, _save, plt
    style = {"voi": (POLICY["voi"][1], "-", "Value-of-information rule"),
             "voi_confirm": (POLICY["voi"][1], "--", "VOI rule + confirm every change"),
             "dfqi": (POLICY["dfqi"][1], ":", "Distributional FQI + PCBF, no confirm (paper)"),
             "expected_c": (POLICY["expected"][1], "-", "Expected-value FQI + confirm"),
             "dist_nobarrier_c": (POLICY["nobarrier"][1], "--", "Distributional FQI + confirm, no barrier"),
             "dfqi_c": (POLICY["dfqi"][1], "-", "Distributional FQI + PCBF + confirm")}
    panels = [("accuracy", "Accuracy", True), ("severe_rate", "Severe errors", True),
              ("questions", "Questions per interview (incl. confirms)", False)]
    fig, ax = plt.subplots(1, 4 if len(eps) else 3, figsize=(19 if len(eps) else 14, 4.3))
    for a, (col, title, pct) in zip(ax, panels):
        for m, (c, ls, lab) in style.items():
            d = df[df.method == m]
            if d.empty:
                continue
            g = d.groupby("rho")[col]
            a.errorbar(g.mean().index, g.mean().values, yerr=1.96 * g.sem().values, color=c, ls=ls, marker="o",
                       ms=4.5, lw=2, capsize=3, label=lab)
        a.set_title(title); a.set_xlabel("Extraction noise ρ")
        if pct:
            a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if len(eps):
        a = ax[3]
        for col, ls, lab in (("severe_rate", "-", "Severe errors"), ("wrong_change_rate", "--", "Any wrong change")):
            g = eps.groupby("eps")[col]
            a.errorbar(g.mean().index, g.mean().values, yerr=1.96 * g.sem().values, color=POLICY["dfqi"][1],
                       ls=ls, marker="o", ms=4.5, lw=2, capsize=3, label=lab)
        a.set_xscale("log"); a.set_title("Barrier sweep with confirm (ρ = 0.2)"); a.set_xlabel("ε (barrier on P(severe))")
        a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); a.legend(fontsize=9)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=10)
    fig.tight_layout()
    _save(fig, out, "fig13_confirm", "Scripted patient and speaker with extraction noise ρ; mean over seeds ± 95% CI; "
          "patient-level 2-fold held-out on the 35 Demo scenarios.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default=default_labels_dir())
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--log-repeats", type=int, default=5)
    ap.add_argument("--eval-repeats", type=int, default=3)
    ap.add_argument("--rhos", default="0,0.1,0.2,0.3")
    ap.add_argument("--parts", default="confirm,eps")
    a = ap.parse_args()
    labels = pd.read_csv(Path(a.labels_dir) / "labels.csv", dtype={"patient_id": str})
    scen = build(labels, 10, 0)
    out = Path(a.labels_dir) / "confirm_study"
    out.mkdir(parents=True, exist_ok=True)
    rhos = [float(x) for x in a.rhos.split(",")]
    cache = {}

    def logs(rho, seed):
        if (rho, seed) not in cache:
            cache[(rho, seed)] = {c: pd.DataFrame(run_episodes(RandomPolicy(0.15), scen, rho, 10**6 + seed, c,
                                                               a.log_repeats, log=True)[1]) for c in (False, True)}
        return cache[(rho, seed)]

    t0 = time.time()
    res, eps_res = [], []
    if "confirm" in a.parts:
        for rho in rhos:
            for seed in range(a.seeds):
                for m, v in heldout(scen, logs(rho, seed), rho, seed, METHODS, a.eval_repeats).items():
                    res.append({"rho": rho, "seed": seed, "method": m, **v})
            print(f"rho={rho} done ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(res).to_csv(out / "confirm.csv", index=False)
    if "eps" in a.parts:
        meth = {f"eps{e}": ("fit", ("distributional", e), True) for e in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)}
        for seed in range(a.seeds):
            for m, v in heldout(scen, logs(0.2, seed), 0.2, seed, meth, a.eval_repeats).items():
                eps_res.append({"rho": 0.2, "seed": seed, "eps": float(m[3:]), **v})
        print(f"eps sweep done ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(eps_res).to_csv(out / "eps.csv", index=False)
    df, eps = pd.DataFrame(res), pd.DataFrame(eps_res)
    if len(df):
        tab = df.groupby(["rho", "method"])[["accuracy", "severe_rate", "wrong_change_rate", "questions",
                                              "confirms"]].mean().round(3)
        print(tab.to_string())
        figure(df, eps, out)
    if len(eps):
        print(eps.groupby("eps")[["accuracy", "severe_rate", "wrong_change_rate", "questions", "confirms"]]
              .mean().round(3).to_string())
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
