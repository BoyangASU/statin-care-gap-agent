"""Reference labels for the MIMIC agent (task A, patient-level screening).

One row per patient: the index admission, the reference facts and the category
from the prototype's guideline rules. Written to <out-dir>/labels.csv, which
`mimic.run_agent` samples from and `mimic.evaluate` scores against. Also writes
`dataset.json` (Demo or credentialed, read by later commands) and `cohort.json`
(cohort size, sample size, label counts).

On the full MIMIC-IV the cohort is large, so `--sample N` draws N patients at random
(seeded) from the eligible cohort before their facts are computed, and `--workers`
reads patients in parallel. `--check-sql` compares every fact with the SQL version in
`mimic/patient_level.py` and prints mismatch counts only. Nothing per patient is printed.

Usage (from the repository root):
    python -m mimic.build_labels --db data/mimic_demo.duckdb --out-dir results_mimic/demo
    MIMIC_DATASET=full python -m mimic.build_labels --sample 5000 --workers 16 --check-sql
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import duckdb
import pandas as pd

from mimic.agent.record import MimicRecord, index_admissions, reference_evidence, reference_facts
from mimic.datasets import default_db, default_labels_dir, write_marker
from mimic.guideline import classify


def label_row(con, subject_id: int, hadm_id: int, lookback_days: int) -> dict:
    rec = MimicRecord(con, subject_id, hadm_id)
    f = reference_facts(rec, lookback_days)
    cat, risk = classify(f)
    ev = reference_evidence(rec)
    return {"patient_id": str(subject_id), "index_hadm_id": hadm_id,
            "index_time": rec.index_time, "label": cat, "pce_risk": risk, **asdict(f),
            **{f"codes_{k}": ";".join(v) for k, v in ev.items()}}


def build_labels(con, min_age=40, max_age=80, lookback_days=365, ids=None, workers=1,
                 progress_every=0) -> pd.DataFrame:
    ids = index_admissions(con, min_age, max_age) if ids is None else ids
    local = threading.local()
    done, lock, t0 = [0], threading.Lock(), time.time()

    def one(pair):
        if not hasattr(local, "cur"):
            local.cur = con.cursor()
        row = label_row(local.cur, pair[0], pair[1], lookback_days)
        if progress_every:
            with lock:
                done[0] += 1
                if done[0] % progress_every == 0:
                    rate = done[0] / (time.time() - t0)
                    print(f"  {done[0]:,}/{len(ids):,} patients ({rate:.1f}/s, "
                          f"~{(len(ids) - done[0]) / rate / 60:.0f} min left)", flush=True)
        return row

    if workers <= 1:
        rows = [one(p) for p in ids]
    else:
        with ThreadPoolExecutor(workers) as ex:
            rows = list(ex.map(one, ids))
    return pd.DataFrame(rows)


FACT_COLS = ["age", "sex", "race", "on_statin", "statin_intolerance", "ascvd", "diabetes", "smoker",
             "bp_treated", "hypertension", "ldl", "total_chol", "hdl", "sbp"]


def check_against_sql(con, df: pd.DataFrame, lookback_days: int) -> dict:
    """Mismatch counts per fact between the Python reference (labels) and patient_level's SQL."""
    from mimic.patient_level import build_patient_table
    build_patient_table(con, lookback_days)
    sql = con.execute("SELECT * FROM pt_facts").df()
    sql["patient_id"] = sql["subject_id"].astype(str)
    m = df.merge(sql, on="patient_id", how="left", suffixes=("", "_sql"), indicator=True)
    out = {"patients": len(df), "missing_in_sql": int((m["_merge"] != "both").sum()),
           "index_admission_differs": int((m["index_hadm_id"] != m["index_hadm_id_sql"]).sum())}
    for c in FACT_COLS:
        a, b = m[c], m[f"{c}_sql"]
        if c in ("ldl", "total_chol", "hdl", "sbp"):
            same = (a.isna() & b.isna()) | ((a - b).abs() < 1e-6)
        else:
            same = a.astype(str) == b.astype(str)
        out[c] = int((~same).sum())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default=default_db())
    ap.add_argument("--out-dir", default=default_labels_dir())
    ap.add_argument("--min-age", type=int, default=40)
    ap.add_argument("--max-age", type=int, default=80)
    ap.add_argument("--lookback-days", type=int, default=365)
    ap.add_argument("--sample", type=int, default=0, help="label N random patients of the cohort (0 = all)")
    ap.add_argument("--seed", type=int, default=0, help="seed of --sample")
    ap.add_argument("--workers", type=int, default=1, help="parallel readers (one DuckDB cursor each)")
    ap.add_argument("--check-sql", action="store_true",
                    help="compare the facts with mimic/patient_level.py's SQL (prints counts only)")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(a.db, read_only=True)
    info = write_marker(out, con, a.db)

    t0 = time.time()
    cohort = index_admissions(con, a.min_age, a.max_age)
    ids = sorted(random.Random(a.seed).sample(cohort, a.sample)) if 0 < a.sample < len(cohort) else cohort
    print(f"Eligible cohort (age {a.min_age}-{a.max_age} at the index admission): {len(cohort):,} patients; "
          f"labelling {len(ids):,} ({'all' if len(ids) == len(cohort) else f'random sample, seed {a.seed}'})",
          flush=True)
    df = build_labels(con, a.min_age, a.max_age, a.lookback_days, ids, a.workers,
                      progress_every=1000 if len(ids) >= 2000 else 0)
    df.sort_values("patient_id").to_csv(out / "labels.csv", index=False)
    counts = df["label"].value_counts()
    summary = {"dataset": info, "n_cohort": len(cohort), "n_labelled": len(df), "sample_seed": a.seed if a.sample else None,
               "min_age": a.min_age, "max_age": a.max_age, "lookback_days": a.lookback_days,
               "label_counts": counts.to_dict(), "seconds": round(time.time() - t0, 1)}
    print(f"{len(df):,} patients -> {out / 'labels.csv'} ({summary['seconds']:.0f} s)")
    print(counts.to_string())
    if a.check_sql:
        chk = check_against_sql(con, df, a.lookback_days)
        summary["check_sql"] = chk
        bad = {k: v for k, v in chk.items() if k != "patients" and v}
        print("SQL check:", "all facts agree" if not bad else f"mismatches {bad}")
    (out / "cohort.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
