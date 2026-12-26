"""Interview error map: where each question policy fails, on the 30-seed Demo study (LLM patient).

For every interviewer and scenario kind (control, stopped statin, intolerance, outside labs):
wrong and severe rates after the interview, and whether the question about the hidden fact was asked
(statin use for a stopped statin, side effects for an intolerance, outside labs for missing labs).
For the learned distributional policy it also recomputes, from the saved q-model and the logged states,
the predicted P(severe) of "stop" at the step where it stopped, for episodes that ended severe and for the
rest: a severe stop the model was confident about is an error the barrier cannot see.

Open Demo data only.   python -m mimic.conversation.error_map --seed-dir results_mimic/demo/interviews/seeds
-> <seed-dir>/error_map_{kinds,stops}.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .offline_q import policy_view

RELEVANT = {"stopped_statin": "statin_use", "intolerance": "side_effects", "outside_labs": "outside_labs"}
RUNS = {"free": ["free"], "ask_all": ["ask_all"], "voi": ["voi"],
        "expected": ["heldout_expected_fold0", "heldout_expected_fold1"],
        "nobarrier": ["heldout_nobarrier_fold0", "heldout_nobarrier_fold1"],
        "dfqi": ["heldout_dist_fold0", "heldout_dist_fold1"]}
MODEL = {"dfqi": "q_dist_fold{k}.json", "nobarrier": "q_nobarrier_fold{k}.json"}


def seed_dirs(root: Path):
    return sorted((p for p in root.iterdir() if p.is_dir() and p.name.startswith("s") and p.name[1:].isdigit()),
                  key=lambda p: int(p.name[1:]))


def topics(r) -> list:
    steps = r["result"].get("steps") or []
    if steps:
        return [s["action"] for s in steps]
    tags = [t.get("topic") for t in r["result"]["transcript"] if t["role"] == "agent" and t.get("topic")]
    return tags or None                      # the free interviewer's turns carry no topic: unknown, not "none"


def collect(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, stops = [], []
    for s in seed_dirs(root):
        for m, runs in RUNS.items():
            for run in runs:
                f = s / run / "interviews.jsonl"
                if not f.exists():
                    continue
                qm = s / "random" / MODEL[m].format(k=run[-1]) if m in MODEL else None
                for line in f.open():
                    r = json.loads(line); kind = r["scenario"]["kind"]; sc = r["score"]; acts = topics(r)
                    rel = RELEVANT.get(kind)
                    rows.append({"seed": s.name, "method": m, "kind": kind, "wrong": not sc["correct_after"],
                                 "severe": bool(sc["severe_after"]), "questions": sc["questions"],
                                 "relevant_asked": (rel in acts) if rel and acts is not None else None,
                                 "side_effects_asked": ("side_effects" in acts) if acts is not None else None})
                    if qm is not None and qm.exists() and r["result"].get("steps"):
                        v = policy_view(r["result"]["steps"], qm)[-1]
                        if v["chosen"] == "stop":
                            stop = next(o for o in v["options"] if o["a"] == "stop")
                            stops.append({"seed": s.name, "method": m, "kind": kind, "severe": bool(sc["severe_after"]),
                                          "wrong": not sc["correct_after"], "p_severe_stop": stop["p"][2],
                                          "p_wrong_stop": stop["p"][1], "eps": v["eps"],
                                          "forced": len(v["options"]) == 1})
    return pd.DataFrame(rows), pd.DataFrame(stops)


def tables(df: pd.DataFrame, st: pd.DataFrame):
    k = df.groupby(["method", "kind"]).agg(
        n=("wrong", "size"), wrong_rate=("wrong", "mean"), severe_rate=("severe", "mean"), severe=("severe", "sum"),
        questions=("questions", "mean"), relevant_asked=("relevant_asked", "mean"),
        severe_relevant_not_asked=("severe", lambda x: int((x & (df.loc[x.index, "relevant_asked"].astype(object) == False)).sum())),
    ).reset_index()
    if len(st):
        st = st.assign(below_eps=st.p_severe_stop <= st.eps)
        s = st.groupby(["method", "severe"]).agg(
            n=("p_severe_stop", "size"), p_severe_median=("p_severe_stop", "median"),
            share_below_barrier=("below_eps", "mean"), share_forced_stop=("forced", "mean")).reset_index()
    else:
        s = pd.DataFrame()
    return k, s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed-dir", default="results_mimic/demo/interviews/seeds")
    a = ap.parse_args()
    root = Path(a.seed_dir)
    df, st = collect(root)
    k, s = tables(df, st)
    k.to_csv(root / "error_map_kinds.csv", index=False)
    s.to_csv(root / "error_map_stops.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.precision", 3)
    print(k.to_string(index=False), "\n"); print(s.to_string(index=False))


if __name__ == "__main__":
    main()
