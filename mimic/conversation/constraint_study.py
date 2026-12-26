"""Safety constraints for the learned question policy (CPU only, scripted patient and speaker).

The interview error map (30 Demo seeds, LLM patient) shows that 13 of the learned policy's 14 severe errors
are stops before the question about the hidden fact: side effects for a hidden intolerance (6), statin use
for a stopped statin (4), outside labs (3). This study compares, on the noise_study harness (scripted
patient, extraction noise rho, random exploration logs, patient-level 2-fold held-out, many seeds):

  voi          hand-designed value-of-information rule (reference)
  dfqi         distributional FQI + PCBF barrier (eps 0.05), as in the main results
  dfqi_c1      + hard constraint: no stop before side_effects was asked
  dfqi_c2      + hard constraint: no stop before side_effects and statin_use were asked
  dfqi_r100    no constraint, severe outcome valued at -100 instead of -20 (reward shaping)
  dfqi_c2_r100 both

Every variant is trained on the same logs per seed, so differences are paired by seed. Aggregates only
(and Demo-derived scenarios). The LLM version of the comparison needs a GPU (run_interviews --policy fqi
with a model fitted with --require-before-stop).

  python -m mimic.conversation.constraint_study --labels-dir results_mimic/demo --seeds 30
  -> <labels-dir>/constraint_study/{runs,summary,paired}.csv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .noise_study import _Policy, metrics, run_episodes
from .offline_q import fit
from .policy import VOI, RandomPolicy
from .scenarios import build, fold_of
from mimic.datasets import default_labels_dir

C1, C2 = ["side_effects"], ["side_effects", "statin_use"]
METHODS = {
    "voi": None,
    "dfqi": {},
    "dfqi_c1": {"require_before_stop": C1},
    "dfqi_c2": {"require_before_stop": C2},
    "dfqi_r100": {"reward_severe": 100.0},
    "dfqi_c2_r100": {"require_before_stop": C2, "reward_severe": 100.0},
}


def heldout(scen, logs, rho, seed, eval_repeats, methods=METHODS):
    rows = {m: [] for m in methods}
    for k in (0, 1):
        train = logs[[fold_of(x, 2) != k for x in logs["sid"]]]
        test = [s for s in scen if fold_of(s.patient_id, 2) == k]
        for m, kw in methods.items():
            pol = VOI() if kw is None else _Policy(fit(train, method="distributional", eps_severe=0.05, **kw))
            rows[m] += run_episodes(pol, test, rho, seed * 7919 + k, eval_repeats)[0]
    out = {}
    for m, r in rows.items():
        d = pd.DataFrame(r)
        out[m] = {**metrics(r), "severe_n": int(d.severe_after.sum()),
                  **{f"severe_{kind}": d[d.kind == kind].severe_after.mean() for kind in sorted(d.kind.unique())}}
    return out


def sign_flip_p(d: np.ndarray, B: int = 20000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation test on per-seed differences."""
    d = d[~np.isnan(d)]
    if not len(d) or np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    flips = rng.choice([-1, 1], size=(B, len(d))) * d
    return float((np.abs(flips.mean(1)) >= obs - 1e-12).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default=default_labels_dir())
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--rhos", default="0,0.1,0.2")
    ap.add_argument("--log-repeats", type=int, default=5)
    ap.add_argument("--eval-repeats", type=int, default=3)
    a = ap.parse_args()
    labels = pd.read_csv(Path(a.labels_dir) / "labels.csv", dtype={"patient_id": str})
    scen = build(labels, 10, 0)
    out = Path(a.labels_dir) / "constraint_study"
    out.mkdir(parents=True, exist_ok=True)
    res, t0 = [], time.time()
    for rho in [float(x) for x in a.rhos.split(",")]:
        for seed in range(a.seeds):
            _, st = run_episodes(RandomPolicy(0.15), scen, rho, 10**6 + seed, a.log_repeats, log=True)
            for m, v in heldout(scen, pd.DataFrame(st), rho, seed, a.eval_repeats).items():
                res.append({"rho": rho, "seed": seed, "method": m, **v})
        print(f"rho={rho} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(res)
    df.to_csv(out / "runs.csv", index=False)
    cols = ["accuracy", "severe_rate", "questions", "reward"]
    g = df.groupby(["rho", "method"])[cols]
    summ = g.mean().join(g.sem().mul(1.96).add_suffix("_ci")).reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    pr = []
    for rho, d in df.groupby("rho"):
        base = d[d.method == "dfqi"].set_index("seed")
        for m in METHODS:
            if m == "dfqi":
                continue
            x = d[d.method == m].set_index("seed")
            for c in cols:
                diff = (x[c] - base[c]).to_numpy()
                pr.append({"rho": rho, "method": m, "vs": "dfqi", "metric": c, "diff": diff.mean(),
                           "p_sign_flip": sign_flip_p(diff)})
    pd.DataFrame(pr).to_csv(out / "paired.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.precision", 4)
    print(summ.to_string(index=False)); print(pd.DataFrame(pr).pivot_table(index=["rho", "method"], columns="metric",
                                                                          values=["diff", "p_sign_flip"]).round(4))


if __name__ == "__main__":
    main()
