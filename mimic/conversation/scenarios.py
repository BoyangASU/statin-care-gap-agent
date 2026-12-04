"""Interview scenarios built from MIMIC-IV patient-level reference facts (labels.csv).

Each scenario has a TRUE state (what the patient knows) and a RECORD (what the chart shows). They
differ in one way a clinician would only learn by asking:

  outside_labs    a real insufficient_data patient (lipids or blood pressure missing in the record);
                  the patient has an outside printout. The values are SIMULATED: copied from another
                  patient with a complete panel, so the truth is plausible but not this person's.
  stopped_statin  the record shows a statin; the patient stopped it after discharge
  intolerance     a statin is indicated; the patient stopped one at another clinic because of muscle pain
  now_smoker      the record says non-smoker; the patient has started smoking again
  control         the record is correct (the agent should change nothing)
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, replace

import pandas as pd

from mimic.guideline import Facts, classify

TYPES = ["outside_labs", "stopped_statin", "intolerance", "now_smoker", "control"]
FIELDS = ["on_statin", "statin_intolerance", "smoker", "ldl", "total_chol", "hdl", "sbp"]
LABS = ["ldl", "total_chol", "hdl", "sbp"]
STATINS = ["simvastatin", "atorvastatin", "rosuvastatin", "pravastatin"]


@dataclass
class Scenario:
    sid: str
    patient_id: str
    kind: str
    truth: Facts
    record: Facts
    statin_name: str
    detail: dict

    @property
    def truth_category(self):
        return classify(self.truth)[0]

    @property
    def record_category(self):
        return classify(self.record)[0]

    def changed_fields(self):
        return [f for f in FIELDS if getattr(self.truth, f) != getattr(self.record, f)]

    def to_dict(self):
        d = asdict(self)
        d.update(truth_category=self.truth_category, record_category=self.record_category,
                 changed_fields=self.changed_fields())
        return d


def fold_of(patient_or_sid: str, folds: int) -> int:
    """Patient-level fold (a scenario id is "<kind>-<patient_id>"), for held-out evaluation."""
    return int(str(patient_or_sid).rsplit("-", 1)[-1]) % folds


def facts_from_row(row) -> Facts:
    def val(k):
        v = row[k]
        if k in ("age",):
            return float(v)
        if k in ("sex", "race"):
            return str(v)
        if k in LABS:
            return None if pd.isna(v) else float(v)
        return False if pd.isna(v) else str(v).lower() in ("true", "1", "1.0")
    return Facts(**{k: val(k) for k in Facts.__dataclass_fields__})


def build(labels: pd.DataFrame, n_per_type: int = 10, seed: int = 0) -> list[Scenario]:
    """Pick patients where each change is meaningful (it changes what the record implies)."""
    rng = random.Random(seed)
    labels = labels.copy()
    labels["patient_id"] = labels["patient_id"].astype(str)
    df = labels[(labels.age >= 40) & (labels.age <= 75)]
    donors = labels.dropna(subset=["ldl", "total_chol", "hdl", "sbp"])
    out = []

    def take(pool, kind, make):
        n = 0
        for _, row in pool.sample(frac=1, random_state=seed).iterrows():
            if n >= n_per_type:
                break
            sc = make(row)
            if sc and (kind == "control" or sc.truth_category != sc.record_category):
                out.append(sc); n += 1

    def outside_labs(row):
        record = facts_from_row(row)
        if record.on_statin or classify(record)[0] != "insufficient_data" or donors.empty:
            return None
        d = donors.sample(1, random_state=rng.randrange(10**6)).iloc[0]
        missing = [k for k in LABS if getattr(record, k) is None]
        truth = replace(record, **{k: float(d[k]) for k in missing})
        return Scenario(f"labs-{row.patient_id}", row.patient_id, "outside_labs", truth, record, "",
                        {"months_ago": rng.choice([2, 3, 4, 5]), "missing": missing,
                         "where": rng.choice(["a pharmacy health screening", "an urgent care clinic",
                                              "a work wellness check"])})

    def stopped(row):
        record = facts_from_row(row)
        if not record.on_statin:
            return None
        return Scenario(f"stop-{row.patient_id}", row.patient_id, "stopped_statin",
                        replace(record, on_statin=False), record, rng.choice(STATINS),
                        {"months_ago": rng.choice([2, 4, 6]),
                         "reason": rng.choice(["kept forgetting to refill it", "the copay went up",
                                               "felt fine and thought it was not needed"])})

    def intolerance(row):
        record = facts_from_row(row)
        if record.on_statin or classify(record)[0] != "indicated":
            return None
        return Scenario(f"intol-{row.patient_id}", row.patient_id, "intolerance",
                        replace(record, statin_intolerance=True), record, rng.choice(STATINS),
                        {"months_ago": rng.choice([6, 9, 12, 18])})

    def now_smoker(row):
        record = facts_from_row(row)
        if record.smoker or record.on_statin:
            return None
        return Scenario(f"smoke-{row.patient_id}", row.patient_id, "now_smoker",
                        replace(record, smoker=True), record, "", {"months_ago": rng.choice([3, 6, 9])})

    def control(row):
        truth = facts_from_row(row)
        return Scenario(f"ctrl-{row.patient_id}", row.patient_id, "control", truth, truth,
                        rng.choice(STATINS) if truth.on_statin else "", {})

    take(df, "outside_labs", outside_labs)
    take(df, "stopped_statin", stopped)
    take(df, "intolerance", intolerance)
    take(df, "now_smoker", now_smoker)
    take(df, "control", control)
    return out
