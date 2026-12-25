"""Build the public showcase page (docs/index.html) from aggregate results and open Demo examples.

Two sources, kept apart on purpose:

  full MIMIC-IV 3.1 (credentialed)   aggregate tables only: summary, summary_ci, field_errors, confusion,
                                     summary.json (token count), offline_* CSVs (incl. the 2x2x3
                                     gate count table) and cohort.json. The run's
                                     decisions.jsonl and the full labels.csv are never opened here.
  MIMIC-IV Demo 2.2 (open, ODbL)     example agent traces and interview transcripts for the replays; the
                                     script refuses a Demo folder that looks credentialed.

Risk-coverage curves are cut to coverage >= 0.5, so every plotted point pools at least half the patients.

    python -m mimic.showcase --full-run qwen_k5_n5000 --out docs/index.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mimic.conversation.offline_q import _softmax, safe_greedy
from mimic.conversation.policy import ORDER
from mimic.datasets import dir_is_credentialed

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_name("showcase_template.html")
PLACEHOLDER = "/*__DATA__*/null"

CURVE_METHODS = ["fixed_rule", "logistic", "dist_critic", "oracle"]


def recs(df: pd.DataFrame) -> list:
    """DataFrame rows as plain dicts, NaN as null."""
    return json.loads(df.to_json(orient="records"))


# ------------------------------------------------------------------ full data (aggregates only) ---------
def full_bundle(full_dir: Path, run: str) -> dict:
    r = full_dir / "runs" / run
    cohort = json.loads((full_dir / "cohort.json").read_text())
    summ = pd.read_csv(r / "summary.csv").rename(columns={"Unnamed: 0": "index"})
    ci = pd.read_csv(r / "summary_ci.csv")
    fields = pd.read_csv(r / "field_errors.csv").rename(
        columns={"error_rate_first_attempt": "error_rate_first", "error_rate_after_self_check": "error_rate_after"})
    conf = pd.read_csv(r / "confusion.csv").set_index("label")
    tokens = json.loads((r / "summary.json").read_text()).get("tokens")
    cfg = json.loads((r / "run_config.json").read_text())

    curves = {}
    rc = pd.read_csv(r / "offline_risk_coverage.csv")
    for m in CURVE_METHODS:
        c = rc[(rc["method"] == m) & (rc["coverage"] >= 0.5)].sort_values("coverage")
        step = max(1, len(c) // 300)
        c = pd.concat([c.iloc[::step], c.iloc[[-1]]]).drop_duplicates()
        curves[m] = c[["coverage", "risk"]].round(5).values.tolist()

    paired = pd.read_csv(r / "offline_paired_tests.csv")
    lc = pd.read_csv(r / "offline_learning_curve.csv")
    gate_csv = r / "offline_gate_table.csv"            # from mimic.offline.gate_table; counts only
    gate = recs(pd.read_csv(gate_csv)) if gate_csv.exists() else None
    order = list(conf.index)
    return {
        "run": run, "k": cfg.get("k"), "model": cfg.get("model"),
        "n_db_patients": cohort["dataset"]["n_patients_in_db"], "n_cohort": cohort["n_cohort"],
        "n_labelled": cohort["n_labelled"], "min_age": cohort["min_age"], "max_age": cohort["max_age"],
        "label_counts_labelled": cohort["label_counts"], "tokens": tokens,
        "agent": {"n": int(summ["n"].iloc[0]), "table": recs(summ), "ci": recs(ci), "fields": recs(fields),
                  "confusion": {"labels": order, "cols": [c for c in conf.columns], "m": conf.values.tolist()}},
        "deferral": {"policies": recs(pd.read_csv(r / "offline_policies.csv").round(5)), "curves": curves,
                     "paired": recs(paired.round(5)), "lc": recs(lc.round(5)),
                     "gate": gate},
    }


# ------------------------------------------------------------------ Demo examples (open data) -----------
def _val(v):
    if isinstance(v, (list, dict)):
        v = json.dumps(v, default=str)
        return v if len(v) <= 80 else v[:77] + "..."
    return str(v)


def _fmt_output(o, max_items=8, max_chars=1200):
    """Tool output as readable text: one line per row, 'key: value' pairs, nulls dropped."""
    if isinstance(o, dict) and isinstance(o.get("rows"), list) and isinstance(o.get("columns"), list):
        o = [dict(zip(o["columns"], r)) for r in o["rows"]]
    if isinstance(o, list):
        if not o:
            return "(none)"
        lines = [" · ".join(f"{k}: {_val(v)}" for k, v in it.items() if v is not None) if isinstance(it, dict)
                 else _val(it) for it in o[:max_items]]
        if len(o) > max_items:
            lines.append(f"… {len(o) - max_items} more")
        text = "\n".join(lines)
    elif isinstance(o, dict):
        text = " · ".join(f"{k}: {_val(v)}" for k, v in o.items() if v is not None)
    else:
        text = str(o)
    return text if len(text) <= max_chars else text[:max_chars] + " …"


def _trace(ep):
    return [{"tool": t["tool"], "args": t.get("args", {}), "text": _fmt_output(t.get("output"))}
            for t in ep.get("trace", [])]


def _example(d, lab, why):
    s0 = d["samples"][0]
    eps = s0.get("episodes") or [{}]
    return {"why": why, "patient": d["patient_id"], "reference": lab, "final": d["category"],
            "confidence": d["confidence"], "deferred": d["deferred"], "verified": d["verified"],
            "votes": [s["final_category"] for s in d["samples"]],
            "first_attempt": {"category": s0["first_category"], "facts": eps[0].get("facts"),
                              "trace": _trace(eps[0]), "problems": s0["first_problems"]},
            "retry": ({"category": s0["final_category"], "facts": eps[-1].get("facts"),
                       "trace": _trace(eps[-1]), "problems": s0["final_problems"]} if len(eps) > 1 else None)}


AGENT_PICKS = [
    ("care_gap", lambda d, l: l == "indicated" and d["category"] == l and not d["deferred"]
     and not d["samples"][0]["first_problems"]),
    ("self_check", lambda d, l: d["samples"][0]["first_problems"] and d["samples"][0]["retried"]
     and d["samples"][0]["final_category"] == l and not d["samples"][0]["final_problems"] and not d["deferred"]),
    ("deferral", lambda d, l: d["deferred"] and d["category"] != l),
]


def demo_agent(demo_dir: Path, run: str) -> dict:
    dec = [json.loads(l) for l in (demo_dir / "runs" / run / "decisions.jsonl").open() if l.strip()]
    ref = pd.read_csv(demo_dir / "labels.csv", dtype={"patient_id": str}).set_index("patient_id")["label"]
    out = []
    for why, test in AGENT_PICKS:
        for d in dec:
            if d["patient_id"] in ref and test(d, ref[d["patient_id"]]):
                out.append(_example(d, ref[d["patient_id"]], why))
                break
    return {"run": run, "n": len(dec), "k": len(dec[0]["samples"]), "examples": out}


METHODS = {"free": ["free"], "voi": ["voi"], "ours": ["heldout_dist_fold0", "heldout_dist_fold1"]}
CONV_PICKS = [
    ("hidden_gap", lambda r: r["ours"]["score"]["hidden_gap"] and r["ours"]["score"]["hidden_gap_found"]
     and r["ours"]["score"]["correct_after"] and r["free"]["score"]["unsupported_findings"] > 0),
    ("free_wrong", lambda r: not r["free"]["score"]["correct_after"] and r["ours"]["score"]["correct_after"]
     and r["voi"]["score"]["correct_after"]),
    ("ours_wrong", lambda r: not r["ours"]["score"]["correct_after"] and r["voi"]["score"]["correct_after"]),
]


def policy_view(steps, model_path: Path) -> list:
    """What the learned interview policy saw at each logged step: for every allowed action the predicted
    P(correct, wrong, severe) and the value E[R] - c_question * N used by the safe greedy rule.
    Recomputed from the saved q-model and the logged state; must reproduce the logged action."""
    m = json.loads(model_path.read_text())
    mu, sd, R = np.array(m["mu"]), np.array(m["sd"]), np.array(m["R"])
    out = []
    for st in steps:
        s = st["state"]
        x = np.r_[(np.array([s[c] for c in m["cols"]], float) - mu) / sd, 1.0]
        allowed = [t for t in ORDER if not s[f"asked_{t}"]] + ["stop"]
        P = {a: _softmax((x @ np.array(m["Bp"][a]))[None, :])[0] for a in allowed}
        N = {a: 0.0 if a == "stop" else max(float(x @ np.array(m["Wn"][a])), 1.0) for a in allowed}
        chosen = safe_greedy(P, N, R, m["c_question"], m["eps_severe"])
        if chosen != st["action"]:
            raise ValueError(f"{model_path}: recomputed action {chosen} != logged {st['action']}")
        out.append({"chosen": chosen, "eps": m["eps_severe"],
                    "options": [{"a": a, "p": [round(float(v), 4) for v in P[a]],
                                 "v": round(float(P[a] @ R - m["c_question"] * N[a]), 3)} for a in allowed]})
    return out


def _iv(row, model_path=None):
    res = row["result"]
    out = {"transcript": res["transcript"], "findings": res["findings"], "escalations": res["escalations"],
           "summary": res["summary"], "score": row["score"],
           "actions": [s["action"] for s in res.get("steps", [])]}
    if model_path is not None and res.get("steps"):
        out["view"] = policy_view(res["steps"], model_path)
    return out


def demo_conversation(seed_dir: Path, setting: str = "plain_heldout") -> dict:
    summ = pd.read_csv(seed_dir / "summary.csv")
    paired = pd.read_csv(seed_dir / "paired.csv")
    examples, used = [], set()
    for s in sorted((p for p in seed_dir.iterdir() if p.is_dir() and p.name.startswith("s")),
                    key=lambda p: int(p.name[1:])):
        by = {}
        try:
            for m, runs in METHODS.items():
                rows = [dict(json.loads(l), _run=run) for run in runs
                        for l in (s / run / "interviews.jsonl").open() if l.strip()]
                by[m] = {r["scenario"]["sid"]: r for r in rows}
        except FileNotFoundError:
            continue
        for why, test in CONV_PICKS:
            if why in used:
                continue
            for sid in sorted(set(by["free"]) & set(by["voi"]) & set(by["ours"])):
                trip = {m: by[m][sid] for m in METHODS}
                if test(trip):
                    # heldout_dist_fold{k} ran the model random/q_dist_fold{k}.json
                    qm = s / "random" / f"q_dist_fold{trip['ours']['_run'][-1]}.json"
                    examples.append({"why": why, "seed": s.name, "scenario": trip["ours"]["scenario"],
                                     "runs": {m: _iv(trip[m], qm if m == "ours" else None) for m in METHODS}})
                    used.add(why)
                    break
        if len(used) == len(CONV_PICKS):
            break
    order = {w: i for i, (w, _) in enumerate(CONV_PICKS)}
    examples.sort(key=lambda e: order[e["why"]])
    return {"setting": setting,
            "table": recs(summ[summ["setting"] == setting]),
            "paired": recs(paired[paired["setting"] == setting]),
            "examples": examples}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--full-dir", default=str(ROOT / "results_mimic" / "full"))
    ap.add_argument("--full-run", default="qwen_k5_n5000")
    ap.add_argument("--demo-dir", default=str(ROOT / "results_mimic" / "demo"))
    ap.add_argument("--demo-run", default="qwen_k3_v4")
    ap.add_argument("--seed-dir", default=None, help="default <demo-dir>/interviews/seeds")
    ap.add_argument("--out", default=str(ROOT / "docs" / "index.html"))
    a = ap.parse_args()
    demo = Path(a.demo_dir)
    if dir_is_credentialed(demo):
        raise SystemExit(f"{demo} looks credentialed; replays may only come from the open MIMIC-IV Demo")
    D = {"full": full_bundle(Path(a.full_dir), a.full_run),
         "demo": demo_agent(demo, a.demo_run),
         "conv": demo_conversation(Path(a.seed_dir) if a.seed_dir else demo / "interviews" / "seeds")}
    html = TEMPLATE.read_text()
    assert PLACEHOLDER in html, "template is missing the data placeholder"
    data = json.dumps(D, default=str, separators=(",", ":")).replace("</", "<\\/")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace(PLACEHOLDER, data))
    ex, cv = D["demo"]["examples"], D["conv"]["examples"]
    print(f"wrote {out} ({out.stat().st_size // 1024} KB): full run {a.full_run}, "
          f"{len(ex)} Demo agent replays ({', '.join(e['why'] for e in ex)}), "
          f"{len(cv)} Demo interview replays ({', '.join(e['why'] + '@' + e['seed'] for e in cv)})")


if __name__ == "__main__":
    main()
