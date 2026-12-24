"""Event-time learners and statin-prompt decisions on MIMIC-IV (Demo or full).

Steps: build the state/transition cohort (cohort.py), split patients into
train / validation / test (60/20/20), fit every method with the same
checkpoint rule on the validation patients, then report on the test patients:
    - 1-year ASCVD Brier, ECE and C-index on test states whose 1-year status
      is known (event within a year, or follow-up of a year or more)
    - for care-gap candidates (not on a statin before or at discharge): the
      predicted untreated 1-year ASCVD risk and how many prompts the risk
      barrier would send at each eps
There is no oracle on real data, so barrier violations cannot be measured here
(see run_synthetic.py for that). Treatment effects learned from logged statin
use are confounded by indication; the decision layer here only uses the
predicted untreated risk.

On the Demo (100 patients, 8 ASCVD events) this is a pipeline check only:
the numbers carry no statistical meaning.

Usage (from the repository root; CPU is enough for the Demo):
    python -m mimic.events.run_mimic --db data/mimic_demo.duckdb --out-dir results_mimic/events/demo
    # full MIMIC-IV (after mimic.db has built data/mimic_full.duckdb), on a compute node:
    python -m mimic.events.run_mimic --db data/mimic_full.duckdb --out-dir results_mimic/events/full --steps 20000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mimic.events.run_synthetic import METHODS

EPS = (0.05, 0.1, 0.15, 0.2)


def split3(data, seed: int):
    rng = np.random.default_rng(seed)
    pats = np.unique(data.group)
    rng.shuffle(pats)
    n = len(pats)
    a, b = int(0.6 * n), int(0.8 * n)
    return data.subset_patients(pats[:a]), data.subset_patients(pats[a:b]), data.subset_patients(pats[b:])


def evaluate(model, test) -> dict:
    from mimic.events.metrics import c_index, calibration, brier
    T, S = test.observed_times()
    known = (S >= 0) | (T >= 1.0)
    out = {"test_states": int(len(test)), "test_states_known_1y": int(known.sum())}
    if known.sum() == 0:
        return out
    p = model.predict(test.X, test.A, horizons=(1.0,))
    y = ((S == 0) & (T <= 1.0)).astype(float)
    out["test_ascvd_1y_events"] = int(y[known].sum())
    out["brier"] = brier(p["risk_ascvd_1y"][known], y[known])
    out.update(calibration(p["risk_ascvd_1y"][known], y[known], bins=min(10, int(known.sum()))))
    out["c_index_ascvd"] = c_index(p["risk_ascvd_1y"], np.where(S >= 0, T, np.inf), (S == 0).astype(int))
    names = test.feature_names
    gap = (test.A == 0) & (test.X[:, names.index("statin_before")] == 0)
    out["care_gap_candidates"] = int(gap.sum())
    if gap.any():
        p0 = model.predict(test.X[gap], np.zeros(int(gap.sum()), dtype=np.int64), horizons=(1.0,))
        r = p0["risk_ascvd_1y"]
        out["untreated_risk_1y"] = {"mean": float(r.mean()), "p50": float(np.median(r)),
                                    "p90": float(np.quantile(r, 0.9))}
        out["barrier_alert_rate"] = {f"{e:g}": float((r > e).mean()) for e in EPS}
    return out


def main():
    import duckdb
    from mimic.events.cohort import build_cohort
    from mimic.events.models import TrainConfig, make_model

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default="data/mimic_demo.duckdb")
    ap.add_argument("--out-dir", default="results_mimic/events/demo")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(a.db, read_only=True)
    data, _ = build_cohort(con)
    tr, va, te = split3(data, a.seed)
    report = {"db": a.db, "cohort": data.summary(), "train": tr.summary(), "val": va.summary(),
              "test": te.summary(), "methods": {}}
    print(json.dumps(report["cohort"], indent=2))
    if data.summary()["ascvd_events"] < 200:
        print("NOTE: fewer than 200 ASCVD events: pipeline check only, no statistical meaning.")
    for name in a.methods:
        cfg = TrainConfig(steps=a.steps, seed=a.seed, eval_every=a.eval_every)
        try:
            model = make_model(name, cfg).fit(tr, va)
        except ValueError as e:          # e.g. no complete returns in a tiny split
            report["methods"][name] = {"error": str(e)}
            print(f"{name}: skipped ({e})")
            continue
        res = evaluate(model, te)
        res["best_val"] = model.best[0]
        report["methods"][name] = res
        print(f"{name}: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                         for k, v in res.items() if not isinstance(v, dict)}))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {out / 'report.json'}")


if __name__ == "__main__":
    main()
