"""Conversation agent harness on synthetic patients with scripted speaker and patient (no model)."""
import numpy as np
import pandas as pd

from mimic.conversation.evaluate import score, summarize
from mimic.conversation.offline_q import LearnedPolicy, fit
from mimic.conversation.patient import ScriptedPatient
from mimic.conversation.policy import VOI, AskAll, PolicyInterviewer, RandomPolicy, ScriptedSpeaker
from mimic.conversation.scenarios import build


def _labels(n=60, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for i in range(n):
        full = rng.random() < 0.6
        rows.append({"patient_id": str(1000 + i), "label": "x", "age": int(rng.integers(45, 74)),
                     "sex": rng.choice(["male", "female"]), "race": "white",
                     "on_statin": rng.random() < 0.3, "statin_intolerance": False, "ascvd": rng.random() < 0.3,
                     "diabetes": rng.random() < 0.3, "smoker": rng.random() < 0.3, "bp_treated": rng.random() < 0.4,
                     "hypertension": rng.random() < 0.5,
                     "ldl": float(rng.integers(60, 200)) if full else np.nan,
                     "total_chol": float(rng.integers(140, 280)) if full else np.nan,
                     "hdl": float(rng.integers(30, 70)) if full else np.nan,
                     "sbp": float(rng.integers(105, 170)) if full or rng.random() < 0.5 else np.nan})
    return pd.DataFrame(rows)


def _run(policy, scen, seed=0):
    rows = []
    for i, s in enumerate(scen):
        r = PolicyInterviewer(policy, ScriptedSpeaker(), seed=seed + i).interview(s, ScriptedPatient())
        rows.append((s, r, score(s, r)))
    return rows


def test_scenarios_differ_from_record_and_policies_recover_truth():
    scen = build(_labels(), n_per_type=5)
    assert {s.kind for s in scen} >= {"outside_labs", "stopped_statin", "control"}
    assert all(s.kind == "control" or s.truth_category != s.record_category for s in scen)
    for pol in (AskAll(), VOI()):
        _, overall = summarize([sc for _, _, sc in _run(pol, scen)])
        assert overall["category_correct_after"] == 1.0 and overall["wrong_changes"] == 0
    voi_q = np.mean([sc["questions"] for _, _, sc in _run(VOI(), scen)])
    assert voi_q < 5                                   # value of information asks fewer questions


def test_offline_q_learns_from_random_logs(tmp_path):
    scen = build(_labels(), n_per_type=5)
    steps = []
    for rep in range(5):
        for s, r, sc in _run(RandomPolicy(0.2), scen, seed=100 * rep):
            for t, st in enumerate(r["steps"]):
                steps.append({"sid": sc["sid"], "repeat": rep, "t": t, "action": st["action"],
                              "episode_reward": sc["reward"], "correct_after": sc["correct_after"], **st["state"]})
    import json
    for method in ("distributional", "expected"):
        path = tmp_path / f"{method}.json"; path.write_text(json.dumps(fit(pd.DataFrame(steps), method=method)))
        rows = _run(LearnedPolicy(path), scen)
        assert all(r["steps"][-1]["action"] == "stop" for _, r, _ in rows)
        assert sum(sc["severe_after"] for _, _, sc in rows) == 0


def test_seeds_summary_stats():
    from mimic.conversation.seeds_summary import sign_flip_p, t_ci
    m, h = t_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and abs(h - 4.303 * 1.0 / 3 ** 0.5) < 1e-9
    assert t_ci([5.0]) == (5.0, 0.0)
    assert sign_flip_p([0, 0, 0]) == 1.0
    assert abs(sign_flip_p([1.0] * 5) - 2 / 32) < 1e-12      # only all-plus and all-minus are as extreme


def test_confirm_action():
    from mimic.conversation.policy import VOIConfirm
    scen = build(_labels(), n_per_type=5)
    rows = [score(s, PolicyInterviewer(VOIConfirm(), ScriptedSpeaker(), confirm=True).interview(s, ScriptedPatient()))
            for s in scen]
    assert all(r["correct_after"] for r in rows) and sum(r["confirms"] for r in rows) > 0
    assert sum(r["conflicts"] for r in rows) == 0          # a deterministic reader always agrees with itself
    steps = []
    for rep in range(3):
        for i, s in enumerate(scen):
            r = PolicyInterviewer(RandomPolicy(0.2), ScriptedSpeaker(), seed=100 * rep + i, confirm=True).interview(
                s, ScriptedPatient())
            sc = score(s, r)
            steps += [{"sid": sc["sid"], "repeat": rep, "t": t, "action": st["action"], "episode_reward": sc["reward"],
                       "correct_after": sc["correct_after"], **st["state"]} for t, st in enumerate(r["steps"])]
    df = pd.DataFrame(steps)
    assert "confirm" in set(df.action)
    for method in ("distributional", "expected"):
        assert "confirm" in fit(df, method=method)["actions"]
