"""Event-time learners (direction A): data container, cohort logic, models, decisions."""
import numpy as np
import pandas as pd

from mimic.events.cohort import FEATURES, build_states
from mimic.events.data import ASCVD, CENSORED, DEATH, TRANSITION, EventData, patient_split
from mimic.events.decide import barrier_eval, budget_prompt
from mimic.events.metrics import c_index, crps_samples
from mimic.events.models import TrainConfig, from_return, make_model, step_reward, to_return
from mimic.events.simulate import SimConfig, oracle_risk, simulate


def _chain():
    # patient 1: 0 -> 1 -> ASCVD ; patient 2: 2 -> censored ; patient 3: 3 -> death
    X = np.array([[60, 0], [61, 1], [70, 0], [80, 3]], dtype=float)
    return EventData(X, [0, 1, 0, 1], [TRANSITION, ASCVD, CENSORED, DEATH], [1.0, 0.5, 2.0, 0.3],
                     [1, -1, -1, -1], [1, 1, 2, 3], ["age", "years_in_care"], ["age", "years_in_care"])


def test_complete_returns_and_observed_times():
    d = _chain()
    T, M = d.mc_targets()
    assert np.allclose(T[[0, 1, 3]], [1.5, 0.5, 0.3]) and np.isnan(T[2])
    assert list(M) == [0, 0, -1, 1]
    T2, S = d.observed_times()
    assert np.allclose(T2, [1.5, 0.5, 2.0, 0.3]) and list(S) == [0, 0, -1, 1]


def test_censored_rows_continue_to_time_advanced_state():
    d = _chain()
    rows, cont, X2, A2 = d.td_arrays(use_censored=True)
    assert list(rows) == [0, 1, 2, 3] and list(cont) == [True, False, True, False]
    assert np.allclose(X2[2], [72, 2]) and A2[2] == 0          # age and years advanced by R = 2
    assert np.allclose(X2[0], d.X[1])
    rows0, cont0, _, _ = d.td_arrays(use_censored=False)
    assert 2 not in rows0 and not cont0[2]


def test_subset_reindexes_successors():
    d = _chain().subset_patients([1, 3])
    assert len(d) == 3 and list(d.nxt) == [1, -1, -1]


def test_return_transform_is_exact_inverse_and_affine():
    T = np.array([0.0, 0.3, 2.0, 9.0])
    assert np.allclose(from_return(to_return(T, 0.5), 0.5), T)
    # Bellman: Z(R + T') = r + g Z(T')
    r, g = step_reward(np.array([1.2]), 0.5)
    assert np.allclose(to_return(1.2 + 3.0, 0.5), r + g * to_return(3.0, 0.5))


def _adm(rows):
    base = {"deathtime": None, "dod": None, "age_at_admit": 65, "gender": "M", "los_days": 3.0,
            "admission_type": "EW EMER.", "index_ascvd_admission": False, "any_ascvd_admission": False,
            "died_in_hospital": False, "discharged_hospice": False, "palliative": False,
            "statin_at_discharge_proxy": False, "prior_statin": False, "n_prior_admissions": 0,
            "ldl_last": None, "dx_diabetes": False, "dx_hypertension": False, "dx_smoker": False, "sbp": None}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_cohort_states_and_next_step_rules():
    adm = _adm([
        # patient 1: plain admission, then an acute ASCVD admission 30 days later (also a state)
        {"subject_id": 1, "hadm_id": 11, "admittime": "2150-01-01", "dischtime": "2150-01-05"},
        {"subject_id": 1, "hadm_id": 12, "admittime": "2150-02-04", "dischtime": "2150-02-10",
         "index_ascvd_admission": True, "any_ascvd_admission": True, "dx_diabetes": True},
        # patient 2: two plain admissions, then in-hospital death
        {"subject_id": 2, "hadm_id": 21, "admittime": "2150-01-01", "dischtime": "2150-01-02"},
        {"subject_id": 2, "hadm_id": 22, "admittime": "2150-07-01", "dischtime": "2150-07-03",
         "statin_at_discharge_proxy": True},
        {"subject_id": 2, "hadm_id": 23, "admittime": "2151-01-01", "dischtime": "2151-01-09",
         "died_in_hospital": True, "deathtime": "2151-01-09"},
        # patient 3: one admission, death recorded after discharge
        {"subject_id": 3, "hadm_id": 31, "admittime": "2150-01-01", "dischtime": "2150-01-11", "dod": "2150-04-11"},
    ])
    data, table = build_states(adm)
    assert list(table["hadm_id"]) == [11, 12, 21, 22, 31]          # death admission is not a state
    assert list(data.kind) == [ASCVD, CENSORED, TRANSITION, DEATH, DEATH]
    assert abs(data.R[0] - 30 / 365.25) < 1e-4
    assert data.nxt[2] == 3 and data.A[3] == 1
    assert table.loc[1, "diabetes"] == 1 and table.loc[1, "ascvd_history"] == 1
    assert data.feature_names == FEATURES


def test_models_fit_and_predict_valid_risks():
    cfg = SimConfig(censor_max=3)
    d, _ = simulate(150, cfg, seed=0)
    tr, va = patient_split(d, 0.3, 0)
    for name in ("pcbf", "pcbf_lam0", "expected_td", "mc_flow", "dt_hazard"):
        m = make_model(name, TrainConfig(steps=40, batch=64, hidden=32, eval_every=20)).fit(tr, va)
        p = m.predict(va.X[:20], va.A[:20], horizons=(1.0,), n=50)
        assert p["T_samples"].shape == (20, 50) and (p["T_samples"] >= 0).all()
        r = p["risk_ascvd_1y"]
        assert ((r >= 0) & (r <= 1)).all() and len(m.val_curve) == 2


def test_oracle_statin_lowers_risk():
    cfg = SimConfig()
    d, lat = simulate(30, cfg, seed=3, censor=False)
    rows = np.arange(10)
    r0 = oracle_risk(lat, rows, 0, cfg, n_mc=400, seed=0)
    r1 = oracle_risk(lat, rows, 1, cfg, n_mc=400, seed=0)
    assert r1.mean() < r0.mean()


def test_decisions_and_metrics():
    true_r0 = np.array([0.3, 0.05, 0.2, 0.01])
    true_r1 = true_r0 * 0.6
    b = barrier_eval(np.array([0.25, 0.02, 0.05, 0.0]), true_r0, true_r1, eps=0.15)
    assert b["alert_rate"] == 0.25 and abs(b["violation_rate"] - 1 / 3) < 1e-9
    assert budget_prompt(np.array([0.1, 0.9, 0.5]), 0.34).tolist() == [False, True, False]
    assert c_index(np.array([3.0, 2.0, 1.0]), np.array([1.0, 2.0, 3.0]), np.array([1, 1, 1])) == 1.0
    assert crps_samples(np.zeros((2, 10)), np.zeros(2)) == 0.0
