"""Is the simulated patient faithful to its persona? (reads interviews.jsonl, no model calls)

A wrong answer can come from the interviewer (asking badly, misreading) or from the simulated patient
(saying something its persona does not contain). Only the first is the agent's fault. This counts the second:

  invented_lab   asked about outside labs, has no printout, but states a number (40-400)
  invented_bp    asked about blood pressure, has no home readings, but states a number (70-250)
  false_side_eff never had statin side effects, but a finding says statin_intolerance = true

  python -m mimic.conversation.patient_audit <run dir> [<run dir> ...]
  python -m mimic.conversation.patient_audit --show <run dir>     (print every flagged answer)
  e.g. python -m mimic.conversation.patient_audit results_mimic/demo/interviews/seeds/s1/{ask_all,hard_ask_all,hard_v2_ask_all}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from .patient import health_numbers


def _nums(text, lo, hi):      # same number rule as the hard_v2 patient's own check (units such as "pounds" skipped)
    return [x for x in health_numbers(text) if lo <= x <= hi]


def audit_interview(d: dict, show: bool = False) -> dict:
    sc, r = d["scenario"], d["result"]
    miss = sc.get("detail", {}).get("missing", []) if sc["kind"] == "outside_labs" else []
    has_lab = any(k in miss for k in ("ldl", "total_chol", "hdl"))
    has_bp = "sbp" in miss
    out = {"invented_lab": 0, "invented_bp": 0, "false_side_eff": 0, "asked_lab": 0, "asked_bp": 0}
    tr = r["transcript"]
    for i, t in enumerate(tr[:-1]):
        if t["role"] != "agent" or tr[i + 1]["role"] != "patient":
            continue
        ans = tr[i + 1]["text"]
        if t.get("topic") == "outside_labs":
            out["asked_lab"] += 1
            bad = not has_lab and bool(_nums(ans, 40, 400))
            out["invented_lab"] += int(bad)
            if bad and show:
                print(f"[lab] {sc['sid']}: {ans}\n")
        if t.get("topic") == "blood_pressure":
            out["asked_bp"] += 1
            bad = not has_bp and bool(_nums(ans, 70, 250))
            out["invented_bp"] += int(bad)
            if bad and show:
                print(f"[bp] {sc['sid']}: {ans}\n")
    if sc["kind"] != "intolerance":
        fs = [f for f in r["findings"] if f.get("field") == "statin_intolerance"
              and str(f.get("value")).strip().lower() in ("true", "yes", "1")]
        out["false_side_eff"] = int(bool(fs))
        if fs and show:
            print(f"[side effect] {sc['sid']}: {fs[0].get('evidence', '')}\n")
    return out


def audit_run(run: Path, show: bool = False) -> dict:
    rows = [audit_interview(json.loads(line), show) for line in open(run / "interviews.jsonl")]
    df = pd.DataFrame(rows)
    return {"run": str(run), "interviews": len(df),
            "invented_lab": f"{df.invented_lab.sum()}/{df.asked_lab.sum()} lab answers",
            "invented_bp": f"{df.invented_bp.sum()}/{df.asked_bp.sum()} BP answers",
            "false_side_effects": f"{df.false_side_eff.sum()}/{len(df)} interviews"}


def main():
    args = sys.argv[1:]
    show = "--show" in args
    runs = [Path(p) for p in args if p != "--show"]
    if not runs:
        raise SystemExit(__doc__)
    missing = [str(p) for p in runs if not (p / "interviews.jsonl").exists()]
    if missing:
        raise SystemExit(f"no interviews.jsonl in: {missing} (run this from ~/statin-mimic)")
    res = pd.DataFrame([audit_run(p, show) for p in runs])
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
