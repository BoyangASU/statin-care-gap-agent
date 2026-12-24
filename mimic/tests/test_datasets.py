"""Dataset switch and data-protection checks (no MIMIC data needed)."""
import json

import duckdb
import pytest

from mimic import datasets as D


def test_defaults_follow_mimic_dataset(monkeypatch):
    monkeypatch.delenv("MIMIC_DATASET", raising=False)
    assert D.default_db() == "data/mimic_demo.duckdb" and D.default_labels_dir() == "results_mimic/demo"
    monkeypatch.setenv("MIMIC_DATASET", "full")
    monkeypatch.setenv("MIMIC_FULL_DB", "/x/full.duckdb")
    assert D.default_db() == "/x/full.duckdb" and D.default_labels_dir() == "results_mimic/full"
    assert D.default_out_dir("describe") == "results_mimic/full/describe"
    monkeypatch.setenv("MIMIC_DATASET", "other")
    with pytest.raises(SystemExit):
        D.current()


def _db_with_patients(n):
    con = duckdb.connect(":memory:")
    con.execute(f"CREATE TABLE patients AS SELECT range AS subject_id FROM range({n})")
    return con


def test_marker_and_credentialed_detection(tmp_path):
    demo, full = _db_with_patients(100), _db_with_patients(5000)
    assert not D.db_is_credentialed(demo) and D.db_is_credentialed(full)
    D.write_marker(tmp_path, full, "full.duckdb")
    assert json.loads((tmp_path / D.MARKER).read_text())["credentialed"] is True
    assert D.dir_is_credentialed(tmp_path)
    D.write_marker(tmp_path, demo, "demo.duckdb")
    assert not D.dir_is_credentialed(tmp_path)


def test_folder_without_marker(tmp_path):
    assert D.dir_is_credentialed(tmp_path)                       # unknown: treated as credentialed
    (tmp_path / "labels.csv").write_text("patient_id\n" + "\n".join(str(i) for i in range(68)) + "\n")
    assert not D.dir_is_credentialed(tmp_path)                   # Demo-sized
    (tmp_path / "labels.csv").write_text("patient_id\n" + "\n".join(str(i) for i in range(500)) + "\n")
    assert D.dir_is_credentialed(tmp_path)


def test_remote_refused_for_credentialed():
    D.check_remote(False, True)
    D.check_remote(True, False)
    with pytest.raises(SystemExit):
        D.check_remote(True, True)


def test_load_sql_sorts_and_trims(tmp_path):
    from mimic.db import _load_sql
    p = tmp_path / "diagnoses_icd.csv"
    p.write_text("subject_id,hadm_id,seq_num,icd_code,icd_version\n1,20,1,I21 ,10\n1,10,2, 4140,9\n1,10,1,I10,10\n")
    types = {"subject_id": "BIGINT", "hadm_id": "BIGINT", "seq_num": "INTEGER", "icd_code": "VARCHAR",
             "icd_version": "INTEGER"}
    rows = duckdb.sql(_load_sql(p, types, "hadm_id, seq_num")).fetchall()
    assert [(r[1], r[2], r[3]) for r in rows] == [(10, 1, "I10"), (10, 2, "4140"), (20, 1, "I21")]
