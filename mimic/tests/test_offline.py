"""Offline deferral dataset and policies on synthetic logged runs (no database needed)."""
import numpy as np
import pandas as pd

from mimic.offline.baselines import summarize
from mimic.offline.dataset import build, material

CONTRA = {"on_statin": False, "statin_intolerance": True, "ascvd": False, "diabetes": False, "smoker": True,
          "bp_treated": False, "hypertension": True, "ldl": None, "total_chol": None, "hdl": None, "sbp": None,
          "age": 60, "sex": "male", "race": "white"}


def test_material_problem_flags_only_category_changes():
    assert not material("Code(s) K766 cited for hypertension do not define hypertension, and no other "
                        "cited code does.", CONTRA)
    assert material("Code(s) 5723 cited for statin_intolerance do not define statin_intolerance.", CONTRA)
    assert material("Diagnoses were not reviewed (call list_diagnoses).", CONTRA)


def _decision(pid, cats, problems=()):
    samples = [{"first_category": c, "first_problems": [], "final_category": c,
                "final_problems": list(problems), "retried": False,
                "episodes": [{"facts": CONTRA, "trace": [], "input_tokens": 10, "output_tokens": 5}]}
               for c in cats]
    return {"patient_id": pid, "samples": samples, "input_tokens": 30, "output_tokens": 15}


def test_build_and_summarize_run_end_to_end():
    rng = np.random.default_rng(0)
    dec, lab = [], []
    for i in range(60):
        good = rng.random() < 0.8
        cats = ["contraindicated"] * 3 if good else ["indicated", "indicated", "contraindicated"]
        dec.append(_decision(str(i), cats))
        lab.append({"patient_id": str(i), "label": "contraindicated"})
    df = build(dec, pd.DataFrame(lab))
    assert len(df) == 60 and df.loc[df["correct"] == 0, "severe"].eq(1).all()
    table, curves, pol = summarize(df)
    assert {"fixed_rule", "dist_critic", "dist_pcbf", "oracle"} <= set(table["method"])
    oracle = pol.set_index("policy").loc["oracle"]
    assert oracle["risk"] == 0 and oracle["severe_auto"] == 0
