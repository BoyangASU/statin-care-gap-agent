"""Synthetic check of the event-time learners and the statin-prompt decision.

For each setting (censoring heaviness x how hidden the latent risk is) and
seed: simulate censored training patients, hold out 20% of them for
checkpoint selection (same rule for every method), fit every method, then
score on fresh uncensored test patients at their first visit:
    - against realized outcomes: 1-year ASCVD Brier, ECE, C-index, CRPS of T
    - against the oracle (true untreated 1-year risk from the full latent
      state): mean absolute error of the predicted untreated risk
    - decisions: true ASCVD events per 1000 at fixed alert budgets, and the
      risk barrier's violation rate at several eps

Usage (CPU is enough; about 2 min per setting and seed with 4 cores):
    python -m mimic.events.run_synthetic --out-dir results_mimic/events/synthetic
    python -m mimic.events.run_synthetic --quick      # 1 setting, 1 seed, short training
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

METHODS = ["pcbf", "pcbf_lam0", "pcbf_nocens", "expected_td", "mc_flow", "dt_hazard"]


def run_one(args: dict) -> list[dict]:
    import torch
    torch.set_num_threads(args.get("threads", 1))
    from mimic.events.data import patient_split
    from mimic.events.decide import decision_table, rule_prompt, events_per_1000
    from mimic.events.metrics import brier, outcome_scores
    from mimic.events.models import TrainConfig, make_model
    from mimic.events.simulate import FEATURES, SimConfig, oracle_risk, simulate

    cfg = SimConfig(censor_max=args["censor_max"], marker_sd=args["marker_sd"])
    seed = args["seed"]
    train, _ = simulate(args["n_train"], cfg, seed=1000 + seed)
    tr, va = patient_split(train, 0.2, seed)
    test, lat = simulate(args["n_test"], cfg, seed=2000 + seed, censor=False)
    first = np.flatnonzero(test.X[:, FEATURES.index("n_prior_visits")] == 0)
    T, M = test.mc_targets()
    true_r0 = oracle_risk(lat, first, 0, cfg, n_mc=args["n_mc"], seed=seed)
    true_r1 = oracle_risk(lat, first, 1, cfg, n_mc=args["n_mc"], seed=seed + 1)
    # oracle row: the true risk under the logged action, scored like a model
    logged = test.A[first]
    true_obs = np.where(logged == 1, true_r1, true_r0)
    y = ((M[first] == 0) & (T[first] <= 1.0)).astype(float)
    base = {"censor_max": args["censor_max"], "marker_sd": args["marker_sd"], "seed": seed,
            "train": tr.summary()}
    rows = [{**base, "method": "oracle", "brier": brier(true_obs, y),
             "mae_untreated_risk": 0.0,
             "decision": decision_table(true_r0, true_r0, true_r1),
             "rule": {"alert_rate": float(rule_prompt(test.X[first], FEATURES).mean()),
                      "events_per_1000": events_per_1000(rule_prompt(test.X[first], FEATURES), true_r0, true_r1)}}]
    for name in args["methods"]:
        t0 = time.time()
        model = make_model(name, TrainConfig(steps=args["steps"], seed=seed)).fit(tr, va)
        p_obs = model.predict(test.X[first], logged)
        p0 = model.predict(test.X[first], np.zeros_like(logged))
        sc = outcome_scores(p_obs, T[first], M[first])
        rows.append({**base, "method": name, "fit_seconds": round(time.time() - t0, 1),
                     "best_val": model.best[0], **sc,
                     "mae_untreated_risk": float(np.abs(p0["risk_ascvd_1y"] - true_r0).mean()),
                     "decision": decision_table(p0["risk_ascvd_1y"], true_r0, true_r1)})
    return rows


def summarize(rows: list[dict]) -> str:
    import pandas as pd
    flat = []
    for r in rows:
        d = {k: r.get(k) for k in ("censor_max", "marker_sd", "seed", "method", "brier", "ece",
                                    "c_index_ascvd", "crps_T", "mae_untreated_risk")}
        dec = r["decision"]
        d["events_at_30pct"] = dec["events_at_30pct"]
        for b in dec["barrier"]:
            if abs(b["eps"] - 0.15) < 1e-9:
                d["viol_eps15"] = b["violation_rate"]
                d["alert_eps15"] = b["alert_rate"]
        flat.append(d)
    df = pd.DataFrame(flat)
    metrics = ["brier", "ece", "c_index_ascvd", "crps_T", "mae_untreated_risk",
               "events_at_30pct", "viol_eps15", "alert_eps15"]
    g = df.groupby(["censor_max", "marker_sd", "method"])[metrics]
    mean, sd = g.mean(), g.std()
    lines = ["| censor_max | marker_sd | method | " + " | ".join(metrics) + " |",
             "|" + "---|" * (3 + len(metrics))]
    for idx in mean.index:
        cells = []
        for m in metrics:
            mu, s = mean.loc[idx, m], sd.loc[idx, m]
            cells.append("" if np.isnan(mu) else (f"{mu:.3f}" if np.isnan(s) else f"{mu:.3f} ± {s:.3f}"))
        lines.append(f"| {idx[0]:g} | {idx[1]:g} | {idx[2]} | " + " | ".join(cells) + " |")
    n_seeds = df["seed"].nunique()
    return (f"Mean ± sd over {n_seeds} seed(s). Lower is better except c_index_ascvd. "
            "events_at_30pct = true ASCVD events within 1 year per 1000 when the top 30% by "
            "predicted untreated risk are prompted. viol_eps15 = share of silent decisions whose "
            "true untreated 1-year risk exceeds 0.15 (barrier eps = 0.15); alert_eps15 = share prompted.\n\n"
            + "\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="results_mimic/events/synthetic")
    ap.add_argument("--censor-max", type=float, nargs="+", default=[2.0, 4.0, 8.0])
    ap.add_argument("--marker-sd", type=float, nargs="+", default=[0.3, 1.5])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=1,
                    help="first seed (seed 0 was used to pick kappa and the step count)")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--n-mc", type=int, default=400)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.censor_max, a.marker_sd, a.seeds, a.steps, a.n_train, a.n_test, a.n_mc = [4.0], [1.5], 1, 500, 600, 300, 100
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    threads = max(1, (os.cpu_count() or 2) // a.jobs)
    jobs = [{"censor_max": c, "marker_sd": m, "seed": s, "methods": a.methods, "n_train": a.n_train,
             "n_test": a.n_test, "n_mc": a.n_mc, "steps": a.steps, "threads": threads}
            for c, m, s in itertools.product(a.censor_max, a.marker_sd,
                                             range(a.seed_start, a.seed_start + a.seeds))]
    rows = []
    with open(out / "rows.jsonl", "w") as fh, ProcessPoolExecutor(a.jobs) as ex:
        for res in ex.map(run_one, jobs):
            for r in res:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            rows.extend(res)
            r0 = res[0]
            print(f"done censor_max={r0['censor_max']} marker_sd={r0['marker_sd']} seed={r0['seed']}", flush=True)
    md = summarize(rows)
    (out / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
