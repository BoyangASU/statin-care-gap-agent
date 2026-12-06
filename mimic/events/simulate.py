"""Synthetic longitudinal patients with known event distributions.

Used to check the event-time learners where the truth is known, before any
real MIMIC-IV run. The simulator is deliberately simple and stated in full:

Patient (fixed): age at entry ~ U(40, 80), female, diabetes, hypertension,
smoker, LDL ~ N(130, 35), prior ASCVD, and a latent "unstable" flag u
(prevalence 20%) that raises ASCVD hazard 5-fold. u is seen only through a
noisy marker z = u + N(0, marker_sd^2): marker_sd small = u is observed,
large = u is hidden, which makes the observed-state event-time distribution a
mixture (heavier-tailed than exponential) and the observed state non-Markov.

Between visits all hazards are constant given the state:
    ASCVD  h_A = exp(b_A + 0.04(age-60) + 0.5 dm + 0.3 htn + 0.5 smk
                     + 0.006(ldl-130) + 0.8 prior + 1.6 u) * (statin_hr if on statin)
    death  h_D = exp(b_D + 0.07(age-60) + 0.4 dm + 0.5 u)
    visit  h_V = visit_rate * exp(0.3 dm + 0.3 prior)
Every visit is an index date (a state). At a visit a patient not yet on a
statin starts one with probability
    sigmoid(-1 + 1.2 prior + 0.8 dm + 0.015(ldl-130) + 0.03(age-60))
(clinical practice; it does not depend on u, so there is no hidden confounding
of the action). Once started, a statin is kept.
Administrative censoring: follow-up ends C ~ U(censor_min, censor_max) years
after entry. Smaller censor_max = more fragmented, more censored chains.

The action at a state is "statin at this visit" (1/0). The truth for any
state and action is computed by Monte Carlo from the full latent state.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mimic.events.data import ASCVD, CENSORED, DEATH, TRANSITION, EventData

FEATURES = ["age", "female", "diabetes", "hypertension", "smoker", "ldl", "prior_ascvd",
            "marker", "statin_before", "n_prior_visits", "years_in_care"]


@dataclass
class SimConfig:
    marker_sd: float = 1.0
    statin_hr: float = 0.6
    b_ascvd: float = -3.2
    b_death: float = -4.2
    visit_rate: float = 0.9
    censor_min: float = 0.5
    censor_max: float = 4.0
    max_years: float = 30.0


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _hazards(cfg: SimConfig, p: dict, age, on_statin):
    lin = (cfg.b_ascvd + 0.04 * (age - 60) + 0.5 * p["dm"] + 0.3 * p["htn"] + 0.5 * p["smk"]
           + 0.006 * (p["ldl"] - 130) + 0.8 * p["prior"] + 1.6 * p["u"])
    hA = np.exp(lin) * np.where(on_statin, cfg.statin_hr, 1.0)
    hD = np.exp(cfg.b_death + 0.07 * (age - 60) + 0.4 * p["dm"] + 0.5 * p["u"])
    hV = cfg.visit_rate * np.exp(0.3 * p["dm"] + 0.3 * p["prior"])
    return hA, hD, hV


def _p_start(p: dict, age):
    return _sigmoid(-1.0 + 1.2 * p["prior"] + 0.8 * p["dm"] + 0.015 * (p["ldl"] - 130) + 0.03 * (age - 60))


def draw_patients(n: int, cfg: SimConfig, rng) -> list[dict]:
    pats = []
    for i in range(n):
        u = float(rng.random() < 0.2)
        pats.append({"id": i, "age0": rng.uniform(40, 80), "female": float(rng.random() < 0.5),
                     "dm": float(rng.random() < 0.3), "htn": float(rng.random() < 0.45),
                     "smk": float(rng.random() < 0.2),
                     "ldl": float(np.clip(rng.normal(130, 35), 50, 300)),
                     "prior": float(rng.random() < 0.25), "u": u,
                     "marker": u + rng.normal(0, cfg.marker_sd)})
    return pats


def _features(p, age, statin_before, n_prior, years):
    return [age, p["female"], p["dm"], p["htn"], p["smk"], p["ldl"], p["prior"], p["marker"],
            float(statin_before), float(n_prior), years]


def simulate(n_patients: int, cfg: SimConfig, seed: int = 0, censor: bool = True):
    """Simulate patients. Returns (EventData, latent) where latent[i] holds what
    the oracle needs for row i: the patient dict, age, statin status before the
    visit, and the visit's years in care."""
    rng = np.random.default_rng(seed)
    X, A, kind, R, nxt, grp, latent = [], [], [], [], [], [], []
    for p in draw_patients(n_patients, cfg, rng):
        C = rng.uniform(cfg.censor_min, cfg.censor_max) if censor else cfg.max_years
        t, on_statin, n_prior = 0.0, False, 0
        while True:
            age = p["age0"] + t
            before = on_statin
            if not on_statin and rng.random() < _p_start(p, age):
                on_statin = True
            row = len(X)
            X.append(_features(p, age, before, n_prior, t))
            A.append(int(on_statin))
            grp.append(p["id"])
            latent.append({"p": p, "age": age, "statin_before": before, "t": t})
            hA, hD, hV = _hazards(cfg, p, age, on_statin)
            dt = [rng.exponential(1 / hA), rng.exponential(1 / hD), rng.exponential(1 / hV), C - t]
            k = int(np.argmin(dt))
            step = float(max(dt[k], 0.0))
            if k == 0:
                kind.append(ASCVD); R.append(step); nxt.append(-1)
                break
            if k == 1:
                kind.append(DEATH); R.append(step); nxt.append(-1)
                break
            if k == 3:
                kind.append(CENSORED); R.append(step); nxt.append(-1)
                break
            kind.append(TRANSITION); R.append(step); nxt.append(row + 1)
            t += step
            n_prior += 1
    data = EventData(np.array(X), np.array(A), np.array(kind), np.array(R), np.array(nxt),
                     np.array(grp), list(FEATURES), ["age", "years_in_care"])
    return data, latent


def oracle(lat: dict, action: int, cfg: SimConfig, n_mc: int, rng, horizon: float | None = None):
    """Monte Carlo futures from a latent state with the given action now and
    clinical practice afterwards. Returns (mode, T) arrays; mode -1 = no event
    before `horizon` (if given) or before max_years."""
    p = lat["p"]
    cap = cfg.max_years if horizon is None else horizon
    t = np.zeros(n_mc)
    on = np.full(n_mc, bool(action))
    alive = np.ones(n_mc, dtype=bool)
    mode = np.full(n_mc, -1)
    T = np.full(n_mc, np.inf)
    while alive.any():
        idx = np.flatnonzero(alive)
        age = lat["age"] + t[idx]
        hA, hD, hV = _hazards(cfg, p, age, on[idx])
        hA = np.broadcast_to(hA, idx.shape); hD = np.broadcast_to(hD, idx.shape)
        hV = np.broadcast_to(hV, idx.shape)
        tot = hA + hD + hV
        step = rng.exponential(1 / tot)
        u = rng.random(len(idx)) * tot
        t_new = t[idx] + step
        over = t_new > cap
        evA = (u < hA) & ~over
        evD = (u >= hA) & (u < hA + hD) & ~over
        vis = ~(evA | evD) & ~over
        mode[idx[evA]] = 0; T[idx[evA]] = t_new[evA]
        mode[idx[evD]] = 1; T[idx[evD]] = t_new[evD]
        alive[idx[evA | evD | over]] = False
        # visits: possible statin start
        vi = idx[vis]
        t[vi] = t_new[vis]
        start = (~on[vi]) & (rng.random(len(vi)) < _p_start(p, lat["age"] + t[vi]))
        on[vi[start]] = True
    return mode, T


def oracle_risk(latent: list[dict], rows: np.ndarray, action: int, cfg: SimConfig,
                horizon: float = 1.0, n_mc: int = 400, seed: int = 0) -> np.ndarray:
    """True P(first event = ASCVD within horizon | latent state, action)."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(rows))
    for j, r in enumerate(rows):
        m, _ = oracle(latent[r], action, cfg, n_mc, rng, horizon)
        out[j] = (m == 0).mean()
    return out
