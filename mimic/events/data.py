"""State/transition container for event-time learning.

Every row is one state: a patient at one index date. Rows of the same patient
are chained in time order. For each row we store what happens next:

    kind = TRANSITION  the patient reaches the next index date after R years
                       without an event; `nxt` points at that row
    kind = ASCVD       the first event is an acute ASCVD admission, R years later
    kind = DEATH       the first event is death, R years later
    kind = CENSORED    follow-up ends after R years with no event and no further
                       index date (no learning target from this row alone)

The hitting time from row i is T_i = R_i + T_nxt(i) for transitions and R_i for
events. Censored rows still enter learning as successor states of the row
before them (that is the point of TD: the chain does not need to reach an event).

Censored rows with R > 0 also carry information: nothing happened for R years.
Dropping them would keep only rows whose next step came before censoring, which
biases one-step times short (the same complete-case bias as Monte Carlo, one
step at a time). When `time_features` are given, a censored row is used as a
continuation to a virtual successor: the same state with those features
advanced by R years and the same action, T_i = R_i + T(virtual). This is exact
when hazards between index dates depend on the state only through the
observed features (memoryless between visits), and an approximation otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TRANSITION, ASCVD, DEATH, CENSORED = 0, 1, 2, 3
KIND_NAMES = {TRANSITION: "transition", ASCVD: "ascvd", DEATH: "death", CENSORED: "censored"}
N_MODES = 2  # event modes: 0 = ASCVD, 1 = death


def mode_of(kind: np.ndarray) -> np.ndarray:
    """Event mode index (0 ASCVD, 1 death) for event rows, -1 otherwise."""
    out = np.full(len(kind), -1, dtype=np.int64)
    out[kind == ASCVD] = 0
    out[kind == DEATH] = 1
    return out


@dataclass
class EventData:
    X: np.ndarray            # (N, d) state features
    A: np.ndarray            # (N,) action at the state: 1 = statin, 0 = no statin
    kind: np.ndarray         # (N,) TRANSITION / ASCVD / DEATH / CENSORED
    R: np.ndarray            # (N,) years until the next index date, event, or censoring
    nxt: np.ndarray          # (N,) row of the next index date, -1 if none
    group: np.ndarray        # (N,) patient id
    feature_names: list[str] = field(default_factory=list)
    time_features: list[str] = field(default_factory=list)   # advance with elapsed years

    def __post_init__(self):
        self.X = np.asarray(self.X, dtype=np.float32)
        self.A = np.asarray(self.A, dtype=np.int64)
        self.kind = np.asarray(self.kind, dtype=np.int64)
        self.R = np.asarray(self.R, dtype=np.float32)
        self.nxt = np.asarray(self.nxt, dtype=np.int64)
        self.group = np.asarray(self.group)
        n = len(self.X)
        assert all(len(v) == n for v in (self.A, self.kind, self.R, self.nxt, self.group))
        bad = (self.kind == TRANSITION) & (self.nxt < 0)
        assert not bad.any(), "transition rows need a successor"
        assert (self.R >= 0).all(), "negative time step"

    def __len__(self) -> int:
        return len(self.X)

    @property
    def n_patients(self) -> int:
        return len(np.unique(self.group))

    def subset_patients(self, patients) -> "EventData":
        """Rows of the given patients, with successor pointers re-indexed."""
        keep = np.isin(self.group, np.asarray(list(patients)))
        idx = np.flatnonzero(keep)
        remap = np.full(len(self), -1, dtype=np.int64)
        remap[idx] = np.arange(len(idx))
        nxt = self.nxt[idx]
        nxt = np.where(nxt >= 0, remap[np.clip(nxt, 0, None)], -1)
        return EventData(self.X[idx], self.A[idx], self.kind[idx], self.R[idx], nxt,
                         self.group[idx], list(self.feature_names), list(self.time_features))

    def td_arrays(self, use_censored: bool = True):
        """One-step targets for TD learners.

        Returns (rows, cont, X2, A2): rows with a one-step target; cont[i] = True
        when row i continues to a successor (real transition, or a censored row
        with R > 0 turned into a virtual successor); X2/A2 = successor features
        and action for every row (meaningful where cont is True).
        """
        n = len(self)
        cont = self.kind == TRANSITION
        X2 = self.X.copy()
        A2 = self.A.copy()
        tr = np.flatnonzero(cont)
        X2[tr] = self.X[self.nxt[tr]]
        A2[tr] = self.A[self.nxt[tr]]
        has_target = self.kind != CENSORED
        if use_censored and self.time_features:
            cen = np.flatnonzero((self.kind == CENSORED) & (self.R > 0))
            cols = [self.feature_names.index(f) for f in self.time_features]
            for c in cols:
                X2[cen, c] = self.X[cen, c] + self.R[cen]
            cont = cont.copy()
            cont[cen] = True
            has_target = has_target.copy()
            has_target[cen] = True
        return np.flatnonzero(has_target), cont, X2, A2

    def mc_targets(self) -> tuple[np.ndarray, np.ndarray]:
        """Complete returns: (T, mode) per row; mode = -1 when the chain is censored.

        Walks each chain backwards from its last row, so it is O(N).
        """
        n = len(self)
        T = np.full(n, np.nan, dtype=np.float64)
        M = np.full(n, -1, dtype=np.int64)
        has_pred = np.zeros(n, dtype=bool)
        has_pred[self.nxt[self.nxt >= 0]] = True
        # order: process successors before predecessors
        order = []
        for start in np.flatnonzero(~has_pred):
            i = start
            chain = []
            while i >= 0:
                chain.append(i)
                i = self.nxt[i] if self.kind[i] == TRANSITION else -1
            order.extend(reversed(chain))
        for i in order:
            k = self.kind[i]
            if k == ASCVD or k == DEATH:
                T[i] = self.R[i]
                M[i] = 0 if k == ASCVD else 1
            elif k == TRANSITION and M[self.nxt[i]] >= 0:
                T[i] = self.R[i] + T[self.nxt[i]]
                M[i] = M[self.nxt[i]]
        return T, M

    def observed_times(self) -> tuple[np.ndarray, np.ndarray]:
        """Classic survival view of every row: (follow-up time, status).

        status = 0 ASCVD, 1 death, -1 censored; the time runs to the event or to
        the end of the patient's follow-up. Used by the censoring-aware direct
        baseline, which sees only the state at the index date.
        """
        n = len(self)
        T = np.zeros(n, dtype=np.float64)
        S = np.full(n, -1, dtype=np.int64)
        done = np.zeros(n, dtype=bool)
        for i in range(n):
            if done[i]:
                continue
            chain = []
            j = i
            while j >= 0 and not done[j]:
                chain.append(j)
                j = self.nxt[j] if self.kind[j] == TRANSITION else -1
            # j is either -1 (chain ended inside `chain`) or an already solved row
            for r in reversed(chain):
                k = self.kind[r]
                if k == TRANSITION:
                    nx = self.nxt[r]
                    T[r] = self.R[r] + T[nx]
                    S[r] = S[nx]
                else:
                    T[r] = self.R[r]
                    S[r] = {ASCVD: 0, DEATH: 1}.get(int(k), -1)
                done[r] = True
        return T, S

    def summary(self) -> dict:
        T, M = self.mc_targets()
        return {
            "patients": int(self.n_patients),
            "states": int(len(self)),
            "transitions": int((self.kind == TRANSITION).sum()),
            "ascvd_events": int((self.kind == ASCVD).sum()),
            "deaths": int((self.kind == DEATH).sum()),
            "censored_chains": int((self.kind == CENSORED).sum()),
            "states_with_complete_return": int((M >= 0).sum()),
            "share_statin_action": float(self.A.mean()) if len(self) else 0.0,
        }


def patient_split(data: EventData, test_frac: float, seed: int) -> tuple[EventData, EventData]:
    rng = np.random.default_rng(seed)
    pats = np.unique(data.group)
    rng.shuffle(pats)
    n_test = max(1, int(round(test_frac * len(pats))))
    return data.subset_patients(pats[n_test:]), data.subset_patients(pats[:n_test])
