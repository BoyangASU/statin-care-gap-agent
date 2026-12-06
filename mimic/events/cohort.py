"""MIMIC-IV (Demo or full) -> states and transitions for event-time learning.

Unit of analysis: a patient at an index date = the discharge of one admission,
using every record up to that moment (all earlier admissions, labs within a
year, outpatient blood pressure). This is the longitudinal setting of
`patient_level.py`, applied at every discharge instead of only the last one.

States: every admission that did not end in death, hospice or palliative care.
Action at a state: statin at discharge (`statin_at_discharge_proxy`, i.e. an
active statin order at discharge or a dose given in the last 48 hours).

What happens next, looking at the patient's next admission j after state k:
    j is an acute ASCVD admission (principal diagnosis acute MI, ischemic
      stroke, other ischemic heart disease or TIA, or a revascularization;
      `index_ascvd_admission` in describe.py)      -> ASCVD, R = admit_j - disch_k
    j ended in death                                -> DEATH, R = death_j - disch_k
    j is itself a state                             -> TRANSITION to j, R = disch_j - disch_k
    j ended in hospice/palliative care              -> DEATH at dod if recorded, else CENSORED
    no later admission: dod recorded                -> DEATH, R = dod - disch_k
    no later admission and no dod                   -> CENSORED, R = 0
The ASCVD check is applied before the death check, so a fatal ASCVD admission
counts as ASCVD.

Known limits (stated in the docs): ASCVD events treated outside this hospital
are invisible (they look like censoring); MIMIC records out-of-hospital death
only up to one year after the last discharge; censoring is set at the last
discharge (R = 0), which is conservative for the direct survival baseline and
does not affect TD (censored rows produce no target on their own).

Only aggregate counts are printed. The state table is written to --out-dir
(keep it local for credentialed MIMIC-IV; the Demo is ODbL).

Usage (from the repository root):
    python -m mimic.events.cohort --db data/mimic_demo.duckdb --out-dir results_mimic/events/cohort
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mimic import codes as C
from mimic.describe import build_admission_table
from mimic.events.data import ASCVD, CENSORED, DEATH, TRANSITION, EventData

FEATURES = ["age", "female", "ascvd_history", "ascvd_this_admission", "diabetes", "hypertension",
            "smoker", "ldl", "ldl_missing", "sbp", "sbp_missing", "statin_before",
            "n_prior_admissions", "years_in_care", "los_days", "emergency_admission"]
YEAR = 365.25


def _admissions(con) -> pd.DataFrame:
    """One row per admission with the flags the cohort needs."""
    build_admission_table(con)  # temp table adm_draft / adm_features
    risk = ",\n           ".join(
        f"bool_or({C.icd_sql(spec, 'd.icd_code', 'd.icd_version')}) AS dx_{name}"
        for name, spec in C.RISK_DX.items())
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE risk_flags AS
    SELECT d.hadm_id,
           {risk}
    FROM diagnoses_icd d GROUP BY d.hadm_id""")
    con.execute("""
    CREATE OR REPLACE TEMP TABLE adm_sbp AS
    SELECT hadm_id, sbp FROM (
      SELECT a.hadm_id,
             try_cast(split_part(o.result_value, '/', 1) AS DOUBLE) AS sbp,
             row_number() OVER (PARTITION BY a.hadm_id ORDER BY o.chartdate DESC, o.seq_num) AS rn
      FROM admissions a JOIN omr o ON o.subject_id = a.subject_id
      WHERE o.result_name LIKE 'Blood Pressure%'
        AND o.chartdate <= a.dischtime::DATE
        AND o.chartdate >= (a.dischtime - INTERVAL 365 DAY)::DATE
        AND try_cast(split_part(o.result_value, '/', 1) AS DOUBLE) BETWEEN 60 AND 300)
    WHERE rn = 1""")
    return con.execute("""
    SELECT f.subject_id, f.hadm_id, f.admittime, f.dischtime, a.deathtime, p.dod,
           f.age_at_admit, f.gender, f.los_days, f.admission_type,
           f.index_ascvd_admission, f.any_ascvd_admission,
           f.died_in_hospital, f.discharged_hospice, f.palliative,
           f.statin_at_discharge_proxy, f.prior_statin, f.n_prior_admissions, f.ldl_last,
           coalesce(r.dx_diabetes, FALSE) AS dx_diabetes,
           coalesce(r.dx_hypertension, FALSE) AS dx_hypertension,
           coalesce(r.dx_current_smoker, FALSE) OR coalesce(r.dx_former_smoker, FALSE) AS dx_smoker,
           s.sbp
    FROM adm_features f
    JOIN admissions a USING (hadm_id)
    JOIN patients p ON p.subject_id = f.subject_id
    LEFT JOIN risk_flags r USING (hadm_id)
    LEFT JOIN adm_sbp s USING (hadm_id)
    ORDER BY f.subject_id, f.admittime""").df()


def build_states(adm: pd.DataFrame) -> tuple[EventData, pd.DataFrame]:
    """Turn the admission table into EventData (pure pandas, testable)."""
    adm = adm.sort_values(["subject_id", "admittime"]).reset_index(drop=True)
    for c in ("admittime", "dischtime", "deathtime", "dod"):
        adm[c] = pd.to_datetime(adm[c])
    g = adm.groupby("subject_id", sort=False)
    # history up to and including this admission
    for src, dst in (("any_ascvd_admission", "ascvd_history"), ("dx_diabetes", "diabetes"),
                     ("dx_hypertension", "hypertension"), ("dx_smoker", "smoker")):
        adm[dst] = g[src].cummax().astype(float)
    adm["years_in_care"] = (adm["dischtime"] - g["admittime"].transform("min")).dt.total_seconds() / 86400 / YEAR
    adm["is_state"] = ~(adm["died_in_hospital"] | adm["discharged_hospice"] | adm["palliative"])

    rows = []
    state_row = {}  # admission index -> state row number
    for i in np.flatnonzero(adm["is_state"].to_numpy()):
        state_row[i] = len(state_row)
    n = len(state_row)
    kind = np.full(n, CENSORED)
    R = np.zeros(n)
    nxt = np.full(n, -1)
    subj = adm["subject_id"].to_numpy()
    for i, r in state_row.items():
        disch = adm.at[i, "dischtime"]
        j = i + 1
        if j < len(adm) and subj[j] == subj[i]:
            nj = adm.loc[j]
            if nj["index_ascvd_admission"]:
                kind[r], R[r] = ASCVD, (nj["admittime"] - disch).total_seconds()
            elif nj["died_in_hospital"]:
                end = nj["deathtime"] if pd.notna(nj["deathtime"]) else nj["dischtime"]
                kind[r], R[r] = DEATH, (end - disch).total_seconds()
            elif nj["is_state"]:
                kind[r], R[r], nxt[r] = TRANSITION, (nj["dischtime"] - disch).total_seconds(), state_row[j]
            elif pd.notna(nj["dod"]):
                kind[r], R[r] = DEATH, (nj["dod"] - disch).total_seconds()
            else:
                kind[r], R[r] = CENSORED, 0.0
        elif pd.notna(adm.at[i, "dod"]):
            kind[r], R[r] = DEATH, (adm.at[i, "dod"] - disch).total_seconds()
        else:
            kind[r], R[r] = CENSORED, 0.0
    R = np.clip(R / 86400 / YEAR, 0, None)

    st = adm.loc[list(state_row)].reset_index(drop=True)
    ldl_med = st["ldl_last"].median() if st["ldl_last"].notna().any() else 100.0
    sbp_med = st["sbp"].median() if st["sbp"].notna().any() else 130.0
    feats = pd.DataFrame({
        "age": st["age_at_admit"].astype(float),
        "female": (st["gender"] == "F").astype(float),
        "ascvd_history": st["ascvd_history"],
        "ascvd_this_admission": st["index_ascvd_admission"].astype(float),
        "diabetes": st["diabetes"], "hypertension": st["hypertension"], "smoker": st["smoker"],
        "ldl": st["ldl_last"].fillna(ldl_med).astype(float),
        "ldl_missing": st["ldl_last"].isna().astype(float),
        "sbp": st["sbp"].fillna(sbp_med).astype(float),
        "sbp_missing": st["sbp"].isna().astype(float),
        "statin_before": st["prior_statin"].astype(float),
        "n_prior_admissions": st["n_prior_admissions"].astype(float),
        "years_in_care": st["years_in_care"].astype(float),
        "los_days": st["los_days"].astype(float),
        "emergency_admission": st["admission_type"].fillna("").str.contains("EMER|URGENT|EW").astype(float),
    })[FEATURES]
    data = EventData(feats.to_numpy(), st["statin_at_discharge_proxy"].astype(int).to_numpy(),
                     kind, R, nxt, st["subject_id"].to_numpy(), list(FEATURES), ["age", "years_in_care"])
    table = pd.concat([st[["subject_id", "hadm_id", "dischtime"]], feats,
                       pd.DataFrame({"action_statin": data.A, "next": [KIND[k] for k in kind],
                                     "years_to_next": R, "next_row": nxt})], axis=1)
    return data, table


KIND = {TRANSITION: "transition", ASCVD: "ascvd", DEATH: "death", CENSORED: "censored"}


def build_cohort(con) -> tuple[EventData, pd.DataFrame]:
    return build_states(_admissions(con))


def main():
    import duckdb
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default="data/mimic_demo.duckdb")
    ap.add_argument("--out-dir", default="results_mimic/events/cohort")
    a = ap.parse_args()
    con = duckdb.connect(a.db, read_only=True)
    data, table = build_cohort(con)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "states.csv.gz", index=False)
    s = data.summary()
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
