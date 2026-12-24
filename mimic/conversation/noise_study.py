"""Extraction-noise study for the question policies (CPU only, no LLM).

The Demo's LLM runs give only about two severe errors per run, too few to compare methods with confidence.
This study replaces the LLM with the scripted patient and speaker and adds controlled extraction noise:
with probability rho, the reading of an answer is wrong. A stated value is misread (a yes/no flipped, or a
number shifted by 25-60 units), or, if the patient stated nothing, a value is invented. This mimics the
errors an LLM extractor makes. Everything else is as in the LLM experiments: 35 Demo scenarios, random
exploration logs (5 episodes per scenario), patient-level 2-fold held-out evaluation, the same costs.

Many seeds make the comparison statistical. Each seed draws new exploration logs and new evaluation noise.

  python -m mimic.conversation.noise_study --labels-dir results_mimic/demo --seeds 20
  -> <labels-dir>/noise_study/{matched,eps,transfer}.csv and figures fig10-fig12 (PNG + PDF)

Experiments:
  matched   train and test at the same noise rho in {0, 0.05, 0.1, 0.2, 0.3}: ask_all, VOI, expected FQI
            (with its logistic stop check), distributional FQI without barrier (eps = 1), and with the
            barrier (eps = 0.05)
  eps       barrier sweep at rho = 0.2
  transfer  logs at rho_train in {0, 0.1, 0.2, 0.3}, test at rho_test = 0.2 (are noisy logs harmful?)
"""
from __future__ import annotations

import argparse
import random
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import score
from .offline_q import LearnedPolicy, fit
from .patient import ScriptedPatient
from .policy import TOPICS, AskAll, PolicyInterviewer, RandomPolicy, ScriptedSpeaker, VOI
from .scenarios import build, fold_of
from mimic.datasets import default_labels_dir

RANGES = {"ldl": (70, 200), "total_chol": (150, 280), "hdl": (30, 70), "sbp": (110, 170)}


class NoisySpeaker(ScriptedSpeaker):
    """Scripted extraction, wrong with probability rho (misread or invented value)."""

    def __init__(self, rho: float, rng: random.Random):
        self.rho, self.rng = rho, rng

    def extract(self, topic, q, a):
        out = super().extract(topic, q, a)
        if self.rng.random() >= self.rho:
            return out
        r = self.rng
        if out:                                            # misread one stated value
            out = [dict(f) for f in out]
            f = r.choice(out)
            if isinstance(f["value"], bool):
                f["value"] = not f["value"]
            else:
                f["value"] = max(20.0, float(f["value"]) + r.choice([-1, 1]) * r.uniform(25, 60))
            return out
        field = r.choice(TOPICS[topic]["fields"])          # invent a value the patient never stated
        if field in RANGES:
            val = float(round(r.uniform(*RANGES[field])))
        else:
            val = r.random() < 0.5
        return [{"field": field, "value": val, "evidence": a}]


class _Policy:
    """Wrap a fitted model dict as a LearnedPolicy without writing it to disk."""

    def __new__(cls, model: dict, eps=None):
        p = LearnedPolicy.__new__(LearnedPolicy)
        p.m, p.kind = model, model.get("kind", "expected")
        p.name = "dfqi_pcbf" if p.kind == "distributional" else "fqi"
        p.cols, p.mu, p.sd = model["cols"], np.array(model["mu"]), np.array(model["sd"])
        p.eps = eps if eps is not None else model.get("eps_severe", 0.05)
        return p


def run_episodes(policy, scenarios, rho, seed, repeats=1, log=False):
    """Interview each scenario `repeats` times; return score rows and (optionally) logged steps."""
    rows, steps = [], []
    for i, s in enumerate(scenarios):
        for rep in range(repeats):
            rng = random.Random(zlib.crc32(repr((seed, s.sid, rep, rho)).encode()))
            agent = PolicyInterviewer(policy, NoisySpeaker(rho, rng), seed=rng.randrange(10**9))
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
            "reward": df.reward.mean()}


def heldout(scen, logs, rho_test, seed, methods, eval_repeats):
    """Train each method on one fold's logs, test on the other fold; pool the rows."""
    rows = {m: [] for m in methods}
    for k in (0, 1):
        train = logs[[fold_of(x, 2) != k for x in logs["sid"]]]
        test = [s for s in scen if fold_of(s.patient_id, 2) == k]
        cache = {}
        for m, spec in methods.items():
            if spec[0] == "rule":
                pol = spec[1]()
            else:
                _, method, eps = spec
                key = (method, eps)
                if key not in cache:
                    kw = {"eps_severe": eps} if method == "distributional" else {}
                    cache[key] = fit(train, method=method, **kw)
                pol = _Policy(cache[key], eps if method == "distributional" else None)
            rows[m] += run_episodes(pol, test, rho_test, seed * 7919 + k, eval_repeats)[0]
    return {m: metrics(r) for m, r in rows.items()}


MAIN = {"ask_all": ("rule", AskAll), "voi": ("rule", VOI),
        "expected": ("fit", "expected", None),
        "dist_nobarrier": ("fit", "distributional", 1.0),
        "dfqi": ("fit", "distributional", 0.05)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default=default_labels_dir())
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--log-repeats", type=int, default=5, help="random episodes per scenario")
    ap.add_argument("--eval-repeats", type=int, default=3, help="test episodes per scenario")
    ap.add_argument("--parts", default="matched,eps,transfer")
    ap.add_argument("--rhos", default="0,0.05,0.1,0.2,0.3")
    a = ap.parse_args()

    labels = pd.read_csv(Path(a.labels_dir) / "labels.csv", dtype={"patient_id": str})
    scen = build(labels, 10, 0)
    out = Path(a.labels_dir) / "noise_study"
    out.mkdir(parents=True, exist_ok=True)
    parts = a.parts.split(",")
    rhos = [float(x) for x in a.rhos.split(",")]
    logs_cache = {}

    def logs(rho, seed):
        if (rho, seed) not in logs_cache:
            _, st = run_episodes(RandomPolicy(0.15), scen, rho, 10**6 + seed, a.log_repeats, log=True)
            logs_cache[(rho, seed)] = pd.DataFrame(st)
        return logs_cache[(rho, seed)]

    t0 = time.time()
    if "matched" in parts:
        res = []
        for rho in rhos:
            for seed in range(a.seeds):
                for m, v in heldout(scen, logs(rho, seed), rho, seed, MAIN, a.eval_repeats).items():
                    res.append({"rho": rho, "seed": seed, "method": m, **v})
            print(f"matched rho={rho} done ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(res).to_csv(out / "matched.csv", index=False)
    if "eps" in parts:
        res, rho = [], 0.2
        meth = {f"eps{e}": ("fit", "distributional", e) for e in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)}
        for seed in range(a.seeds):
            for m, v in heldout(scen, logs(rho, seed), rho, seed, meth, a.eval_repeats).items():
                res.append({"rho": rho, "seed": seed, "eps": float(m[3:]), **v})
        print(f"eps sweep done ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(res).to_csv(out / "eps.csv", index=False)
    if "transfer" in parts:
        res, rho_test = [], 0.2
        meth = {"expected": MAIN["expected"], "dfqi": MAIN["dfqi"]}
        for rho_train in (0.0, 0.1, 0.2, 0.3):
            for seed in range(a.seeds):
                for m, v in heldout(scen, logs(rho_train, seed), rho_test, seed, meth, a.eval_repeats).items():
                    res.append({"rho_train": rho_train, "rho_test": rho_test, "seed": seed, "method": m, **v})
        print(f"transfer done ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(res).to_csv(out / "transfer.csv", index=False)
    print(f"Saved to {out}. Figures: python -m mimic.conversation.noise_figures --labels-dir {a.labels_dir}")


if __name__ == "__main__":
    main()
