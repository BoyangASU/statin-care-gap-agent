"""Which MIMIC-IV copy a command works on (Demo or full), and the data-protection checks.

Pick the dataset with the environment variable MIMIC_DATASET (default: demo):

    MIMIC_DATASET=full python -m mimic.build_labels       # full DB, results_mimic/full

It only changes the default --db and --labels-dir; passing them explicitly still works.
Paths for the full copy can be overridden with MIMIC_FULL_DB and MIMIC_FULL_RESULTS.

Credentialed data (full MIMIC-IV) must never go to an external model service, and per-patient
output (patient ids, categories, traces) stays in files on Sol instead of being printed.
`build_labels` writes `dataset.json` into the labels folder; every later command reads it to know
whether the folder holds credentialed data. A folder without that marker is treated as credentialed
unless it is clearly the Demo (at most DEMO_MAX_PATIENTS patients).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DEMO_MAX_PATIENTS = 100          # MIMIC-IV Demo 2.2 has exactly 100 patients
MARKER = "dataset.json"


def _full_db() -> str:
    return os.environ.get("MIMIC_FULL_DB", f"/scratch/{os.environ.get('USER', 'user')}/mimic/mimic_iv.duckdb")


def _full_results() -> str:
    return os.environ.get("MIMIC_FULL_RESULTS", "results_mimic/full")


def current() -> str:
    name = os.environ.get("MIMIC_DATASET", "demo").strip().lower()
    if name not in ("demo", "full"):
        raise SystemExit(f"MIMIC_DATASET={name!r}: use demo or full")
    return name


def default_db() -> str:
    return _full_db() if current() == "full" else "data/mimic_demo.duckdb"


def default_labels_dir() -> str:
    return _full_results() if current() == "full" else "results_mimic/demo"


# ------------------------------------------------------------------ credentialed or not
def db_is_credentialed(con) -> bool:
    """True unless the database is the public Demo (judged by its patient count)."""
    n = con.execute("SELECT count(*) FROM patients").fetchone()[0]
    return n > DEMO_MAX_PATIENTS


def write_marker(out_dir: str | Path, con, db_path: str) -> dict:
    n = con.execute("SELECT count(*) FROM patients").fetchone()[0]
    info = {"credentialed": n > DEMO_MAX_PATIENTS, "db": str(db_path), "n_patients_in_db": int(n)}
    Path(out_dir, MARKER).write_text(json.dumps(info, indent=2))
    return info


def dir_is_credentialed(labels_dir: str | Path) -> bool:
    p = Path(labels_dir) / MARKER
    if p.exists():
        return bool(json.loads(p.read_text()).get("credentialed", True))
    labels = Path(labels_dir) / "labels.csv"
    if labels.exists():
        with labels.open() as fh:
            n_rows = sum(1 for _ in fh) - 1
        return n_rows > DEMO_MAX_PATIENTS
    return True


def check_remote(allow_remote: bool, credentialed: bool) -> None:
    """--allow-remote is only ever acceptable for the public Demo."""
    if allow_remote and credentialed:
        raise SystemExit("Refusing --allow-remote: this is credentialed MIMIC-IV. Records may only go to a "
                         "model server on this cluster (localhost or a bare node name such as sg017).")


def default_out_dir(sub: str) -> str:
    """Folder for descriptive outputs (describe, patient_level), kept apart per dataset."""
    return f"{_full_results()}/{sub}" if current() == "full" else f"results_mimic/{sub}"
