"""Turn a logged agent run (decisions.jsonl + labels.csv) into an offline dataset for learning deferral.

One row per patient. The agent's majority answer is fixed; the only decision left is accept or defer,
so both outcomes are known for every row:
    r_accept = +1 if correct, -c_wrong if wrong, -c_severe if a severe error
    r_defer  = -c_defer
Severe error: a statin is recommended (indicated / consider) for a contraindicated patient, or a care
gap (reference indicated) is answered as anything other than indicated / consider / contraindicated.

Features use only what the logs contain at decision time (no reference label). `--k` keeps the first
k samples of each patient, so a k = 5 run also yields the k = 3 dataset.

Usage:  python -m mimic.offline.dataset --labels-dir results_mimic/demo --run qwen_k3_v3
        -> <run>/offline_dataset.csv
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from mimic import codes as C
from mimic.guideline import Facts, classify
from mimic.datasets import default_labels_dir

FACTS = ["on_statin", "statin_intolerance", "ascvd", "diabetes", "smoker", "bp_treated", "hypertension",
         "ldl", "total_chol", "hdl", "sbp"]
BOOL_FACTS = FACTS[:7]
RECOMMEND = {"indicated", "consider"}
PROBLEM_TYPES = {                       # substring of a verifier message -> feature name
    "most recent plausible": "prob_lab",
    "on_statin=": "prob_on_statin",
    "is not in this patient's record": "prob_code_absent",
    "does not define": "prob_code_wrong",
    "no supporting ICD code": "prob_code_missing",
    "does not follow from": "prob_category",
    "No valid decision": "prob_no_decision",
    "Diagnoses were not reviewed": "prob_no_dx",
}
INTOL_SPECS = [C.JUSTIFIED_DX[k] for k in ("statin_adverse_effect", "drug_myopathy", "rhabdomyolysis",
                                            "liver_disease", "pregnancy")]
ASCVD_SPECS = list(C.ASCVD_DX.values())
# Not in FEATURES (the deployed critic does not use them); group_constraint --features +ascvd adds them.
EXTRA_FEATURES = {"+ascvd": ["ascvd_codes_seen", "ascvd_seen_but_false"]}
FEATURES = (["agree", "n_distinct", "fact_agree", "majority_verified", "retried_frac", "n_prob_first",
             "n_prob_final"] + sorted(set(PROBLEM_TYPES.values())) +
            ["ans_indicated", "ans_consider", "ans_contraindicated", "ans_insufficient", "ans_on_statin",
             "ans_not_indicated", "n_true_facts", "tools_mean", "tokens_mean_k", "step_limit_frac",
             "guideline_called_frac", "n_dx_codes", "intol_codes_seen", "intol_seen_but_false",
             "maj_material_problem", "maj_immaterial_only"])


def severe(label: str, pred: str | None) -> bool:
    if label == "contraindicated":
        return pred in RECOMMEND
    if label == "indicated":
        return pred not in RECOMMEND | {"contraindicated"}
    return False


def _classify(facts: dict):
    try:
        return classify(Facts(**{k: facts.get(k) for k in Facts.__dataclass_fields__}))[0]
    except Exception:
        return None


def material(problem: str, facts: dict) -> bool:
    """Could fixing this verifier problem change the guideline category?

    The fact the problem names is perturbed (a yes/no fact flipped; a lab set to the value the message
    reports, or to null) and the guideline is re-run. Problems that name no fact (no decision, no
    diagnosis review, category mismatch) count as material. Uses only logged information.
    """
    named = [f for f in FACTS if f + "=" in problem or f"for {f}" in problem]
    if not named:
        return True
    base = _classify(facts)
    for f in named:
        alt = dict(facts)
        if f in BOOL_FACTS:
            alt[f] = not bool(facts.get(f))
        else:
            m = re.search(r"index time is ([0-9]+(?:\.[0-9]+)?|None)", problem)
            alt[f] = float(m.group(1)) if m and m.group(1) != "None" else None
        if _classify(alt) != base:
            return True
    return False


def _norm(v):
    if isinstance(v, bool) or v is None:
        return v
    try:
        return round(float(v), 1)
    except (TypeError, ValueError):
        return str(v)


def _dx_rows(ep) -> list:
    for t in ep.get("trace", []):
        out = t.get("output")
        if t.get("tool") == "list_diagnoses" and isinstance(out, dict) and "rows" in out:
            return out["rows"]
    return []


def patient_row(d: dict, k: int | None = None) -> dict:
    samples = d["samples"][:k] if k else d["samples"]
    n = len(samples)
    cats = [s["final_category"] for s in samples]
    top, cnt = Counter(cats).most_common(1)[0]
    finals = [s["episodes"][-1] if s.get("episodes") else {} for s in samples]
    firsts = [s["episodes"][0] if s.get("episodes") else {} for s in samples]
    facts = [e.get("facts") or {} for e in finals]
    fact_agree = np.mean([len({_norm(f.get(x)) for f in facts}) == 1 for x in FACTS]) if facts else 0.0
    row = {"patient_id": str(d["patient_id"]), "k": n, "majority": top,
           "agree": cnt / n, "n_distinct": len(set(cats)), "fact_agree": float(fact_agree),
           "majority_verified": float(all(not s["final_problems"] for s in samples if s["final_category"] == top)),
           "retried_frac": float(np.mean([s["retried"] for s in samples])),
           "n_prob_first": float(np.mean([len(s["first_problems"]) for s in samples])),
           "n_prob_final": float(np.mean([len(s["final_problems"]) for s in samples]))}
    for name in set(PROBLEM_TYPES.values()):
        row[name] = 0.0
    for s in samples:
        for p in s["first_problems"] + s["final_problems"]:
            for key, name in PROBLEM_TYPES.items():
                if key in p:
                    row[name] += 1 / n
    for c, name in [("indicated", "ans_indicated"), ("consider", "ans_consider"),
                    ("contraindicated", "ans_contraindicated"), ("insufficient_data", "ans_insufficient"),
                    ("on_statin", "ans_on_statin"), ("not_indicated", "ans_not_indicated")]:
        row[name] = float(top == c)
    maj = [f for f, s in zip(facts, samples) if s["final_category"] == top] or facts
    row["n_true_facts"] = float(np.mean([sum(bool(f.get(x)) for x in BOOL_FACTS) for f in maj]))
    eps = [e for s in samples for e in s.get("episodes", [])]
    row["tools_mean"] = float(np.mean([len(e.get("trace", [])) for e in eps])) if eps else 0.0
    row["tokens_mean_k"] = float(np.mean([e.get("input_tokens", 0) + e.get("output_tokens", 0) for e in eps]) / 1000) if eps else 0.0
    row["step_limit_frac"] = float(np.mean([e.get("error") == "step limit reached" for e in eps])) if eps else 0.0
    row["guideline_called_frac"] = float(np.mean([any(t["tool"] == "check_statin_guideline" for t in e.get("trace", []))
                                                  for e in eps])) if eps else 0.0
    dx = next((r for r in (_dx_rows(e) for e in firsts + finals) if r), [])
    row["n_dx_codes"] = float(len(dx))
    seen = any(len(r) >= 2 and any(C.icd_match(str(r[0]), int(r[1]), sp) for sp in INTOL_SPECS) for r in dx)
    row["intol_codes_seen"] = float(seen)
    row["intol_seen_but_false"] = float(seen and not any(bool(f.get("statin_intolerance")) for f in maj))
    seen_a = any(len(r) >= 2 and any(C.icd_match(str(r[0]), int(r[1]), sp) for sp in ASCVD_SPECS) for r in dx)
    row["ascvd_codes_seen"] = float(seen_a)
    row["ascvd_seen_but_false"] = float(seen_a and not any(bool(f.get("ascvd")) for f in maj))
    maj_samples = [(s, f) for s, f in zip(samples, facts) if s["final_category"] == top]
    probs = [material(p, f) for s, f in maj_samples for p in s["final_problems"]]
    row["maj_material_problem"] = float(any(probs))
    row["maj_immaterial_only"] = float(bool(probs) and not any(probs))   # unverified only for harmless reasons
    row["tokens_total"] = d.get("input_tokens", 0) + d.get("output_tokens", 0)
    row["samples"] = json.dumps(cats)          # per-sample answers, for multi-step replay later
    return row


def build(decisions: list[dict], labels: pd.DataFrame, k: int | None = None,
          c_wrong: float = 5.0, c_severe: float = 20.0, c_defer: float = 0.3) -> pd.DataFrame:
    lab = labels.set_index("patient_id")["label"]
    rows = []
    for d in decisions:
        pid = str(d["patient_id"])
        if pid not in lab.index:
            continue
        r = patient_row(d, k)
        r["label"] = lab[pid]
        r["correct"] = float(r["majority"] == r["label"])
        r["severe"] = float(severe(r["label"], r["majority"]))
        r["r_accept"] = 1.0 if r["correct"] else (-c_severe if r["severe"] else -c_wrong)
        r["r_defer"] = -c_defer
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels-dir", default=default_labels_dir())
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int, help="use only the first k samples of each patient")
    ap.add_argument("--c-wrong", type=float, default=5.0)
    ap.add_argument("--c-severe", type=float, default=20.0)
    ap.add_argument("--c-defer", type=float, default=0.3)
    a = ap.parse_args()
    base = Path(a.labels_dir); run = base / "runs" / a.run
    labels = pd.read_csv(base / "labels.csv", dtype={"patient_id": str})
    dec = [json.loads(l) for l in (run / "decisions.jsonl").open() if l.strip()]
    df = build(dec, labels, a.k, a.c_wrong, a.c_severe, a.c_defer)
    out = run / (f"offline_dataset_k{a.k}.csv" if a.k else "offline_dataset.csv")
    df.to_csv(out, index=False)
    print(f"{len(df)} patients, {len(FEATURES)} features -> {out}")
    print(f"majority correct {df['correct'].mean():.3f}, severe errors {int(df['severe'].sum())}")


if __name__ == "__main__":
    main()
