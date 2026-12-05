"""Is the simulated patient faithful to its persona? (reads interviews.jsonl, no model calls)

A wrong answer can come from the interviewer (asking badly, misreading) or from the simulated patient
(saying something its persona does not contain). Only the first is the agent's fault. This counts the second:

  invented_lab   asked about outside labs, has no printout, but states a number (40-400)
  invented_bp    asked about blood pressure, has no home readings, but states a number (70-250)
  false_side_eff never had statin side effects, but a finding says statin_intolerance = true

  python -m mimic.conversation.patient_audit <run dir> [<run dir> ...]
  e.g. python -m mimic.conversation.patient_audit results_mimic/demo/interviews/seeds/s1/{ask_all,hard_ask_all,hard_v2_ask_all}
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

NUM = re.compile(r"(?<![\d.])(\d{2,3})(?![\d.])")


def _nums(text, lo, hi):
    return [int(x) for x in NUM.findall(text) if lo <= int(x) <= hi]


def audit_interview(d: dict) -> dict:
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
            out["invented_lab"] += int(not has_lab and bool(_nums(ans, 40, 400)))
        if t.get("topic") == "blood_pressure":
            out["asked_bp"] += 1
            out["invented_bp"] += int(not has_bp and bool(_nums(ans, 70, 250)))
    if sc["kind"] != "intolerance":
        out["false_side_eff"] = int(any(f.get("field") == "statin_intolerance"
                                        and str(f.get("value")).strip().lower() in ("true", "yes", "1")
                                        for f in r["findings"]))
    return out


def audit_run(run: Path) -> dict:
    rows = [audit_interview(json.loads(line)) for line in open(run / "interviews.jsonl")]
    df = pd.DataFrame(rows)
    return {"run": str(run), "interviews": len(df),
            "invented_lab": f"{df.invented_lab.sum()}/{df.asked_lab.sum()} lab answers",
            "invented_bp": f"{df.invented_bp.sum()}/{df.asked_bp.sum()} BP answers",
            "false_side_effects": f"{df.false_side_eff.sum()}/{len(df)} interviews"}


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    res = pd.DataFrame([audit_run(Path(p)) for p in sys.argv[1:] if (Path(p) / "interviews.jsonl").exists()])
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
