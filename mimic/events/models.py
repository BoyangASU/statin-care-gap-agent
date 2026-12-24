"""Event-time models: one distributional TD learner (PCBF) and three baselines.

All four learn, for a state s and action a, the joint distribution of the first
event (mode m in {ASCVD, death}) and the time T until it, where the action is
taken at s and later actions follow logged clinical practice (the next state's
recorded action), i.e. a SARSA-style evaluation of the behaviour policy after
the first step.

    PCBFFlow      flow-matching return distribution trained with the
                  path-coupled Bellman target of PCBF (Xu, Zou, Yang, Yan,
                  ICML 2026, arXiv:2605.08253), with the lambda control variate.
                  Return = discounted survival time (see below).
                  The event mode is a second GVF head trained by TD on soft
                  targets; the flow is conditioned on the mode, so the pair
                  (m, T) obeys (m_s, T_s) = (m_s', R + T_s') on transitions.
    MCFlow        the same flow network trained on complete returns only
                  (rows whose chain reaches an event; censored chains dropped).
    ExpectedTD    TD on the mean return plus the same mode head; the time
                  distribution is taken as exponential with that mean return.
                  This is the "expected value" counterpart of PCBFFlow.
    DTHazard      censoring-aware direct survival model: discrete-time
                  competing-risk hazards from the index-date state only,
                  trained by the censored likelihood (no bootstrapping).

Return. With discount rate kappa > 0 (per year) the learned return is the
survival-time GVF of Yan, Sarabi, Zou, Xu (arXiv:2607.22268),
    Z = integral_0^T exp(-kappa u) du = (1 - exp(-kappa T)) / kappa,
which is bounded by 1/kappa and obeys the affine Bellman equation
    Z_s = r + g Z_s',  r = (1 - exp(-kappa R)) / kappa,  g = exp(-kappa R)
over a step of R years. Because T = -log(1 - kappa Z) / kappa is monotone, every
sample of Z maps to an exact sample of T (no certainty-equivalent step is
needed when the whole distribution is learned). kappa = 0 gives the raw
hitting time (gamma = 1), whose TD errors compound over long chains. Model
units are returns divided by `time_scale`.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mimic.events.data import N_MODES, EventData, mode_of


@dataclass
class TrainConfig:
    steps: int = 3000
    batch: int = 512
    lr: float = 1e-3
    hidden: int = 128
    tau: float = 0.005          # Polyak rate of the target networks
    lam: float = 0.5            # PCBF control-variate weight (0 = plain sample Bellman target)
    euler_steps: int = 10       # ODE steps for sampling, as in the PCBF paper
    time_scale: float = 2.0     # years per model unit
    discount: float = 0.5       # kappa per year (1/kappa = 2 years); 0 = undiscounted hitting time
    weight_decay: float = 1e-5
    seed: int = 0
    eval_every: int = 250       # with a validation set: keep the checkpoint with the best score
    use_censored: bool = True   # TD learners: censored rows bootstrap from a time-advanced state
    verbose: bool = False


def _mlp(d_in: int, hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, d_out))


class _Standardizer:
    def __init__(self, X: np.ndarray):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6

    def __call__(self, X: np.ndarray) -> torch.Tensor:
        return torch.as_tensor((X - self.mu) / self.sd, dtype=torch.float32)


def _sa(Xs: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    return torch.cat([Xs, A.float().unsqueeze(-1)], dim=-1)


def _soft_ce(logits: torch.Tensor, target_p: torch.Tensor) -> torch.Tensor:
    return -(target_p * F.log_softmax(logits, dim=-1)).sum(-1).mean()


def _polyak(target: nn.Module, online: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for pt, po in zip(target.parameters(), online.parameters()):
            pt.mul_(1 - tau).add_(po, alpha=tau)


def to_return(T_years, kappa: float):
    """Hitting time (years) -> discounted survival return (years)."""
    T = np.asarray(T_years, dtype=np.float64)
    return T if kappa <= 0 else (1 - np.exp(-kappa * T)) / kappa


def from_return(Z, kappa: float):
    """Discounted survival return -> hitting time (years); inverse of to_return."""
    Z = np.clip(np.asarray(Z, dtype=np.float64), 0, None)
    if kappa <= 0:
        return Z
    return -np.log(np.clip(1 - kappa * Z, 1e-12, None)) / kappa


def step_reward(R_years, kappa: float):
    """(reward, discount) of a step of R years in model-free return units."""
    R = np.asarray(R_years, dtype=np.float64)
    g = np.ones_like(R) if kappa <= 0 else np.exp(-kappa * R)
    return to_return(R, kappa), g


class _Base:
    name = "base"

    def __init__(self, cfg: TrainConfig | None = None):
        self.cfg = cfg or TrainConfig()
        self.history: list[float] = []

    def _setup(self, data: EventData, val: EventData | None):
        torch.manual_seed(self.cfg.seed)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.std = _Standardizer(data.X)
        self.d = data.X.shape[1]
        self.val = val
        self.best = (np.inf, None)
        self.val_curve: list[tuple[int, float]] = []

    # Subclasses list the modules that define the fitted model (the ones used to predict).
    def _eval_modules(self) -> dict[str, nn.Module]:
        raise NotImplementedError

    def val_score(self, val: EventData) -> float:
        """Censoring-aware validation score: 1-year ASCVD Brier on rows whose
        1-year status is known, plus 1-year Brier on any event (so the time
        distribution is checked too). Lower is better."""
        T, S = val.observed_times()
        known = (S >= 0) | (T >= 1.0)
        rows = np.flatnonzero(known)
        p = self.predict(val.X[rows], val.A[rows], horizons=(1.0,), n=100)
        y_a = ((S == 0) & (T <= 1.0)).astype(float)[rows]
        y_any = ((S >= 0) & (T <= 1.0)).astype(float)[rows]
        any_pred = p["risk_ascvd_1y"] + p["risk_death_1y"]
        return float(np.mean((p["risk_ascvd_1y"] - y_a) ** 2) + np.mean((any_pred - y_any) ** 2))

    def _checkpoint(self, step: int) -> None:
        if self.val is None or (step + 1) % self.cfg.eval_every:
            return
        sc = self.val_score(self.val)
        self.val_curve.append((step + 1, sc))
        if sc < self.best[0]:
            self.best = (sc, {k: copy.deepcopy(m.state_dict()) for k, m in self._eval_modules().items()})

    def _restore_best(self) -> None:
        if self.best[1] is not None:
            for k, m in self._eval_modules().items():
                m.load_state_dict(self.best[1][k])

    # Every model implements sample(X, A, n) -> (mode samples, T samples in years).
    def sample(self, X: np.ndarray, A: np.ndarray, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def predict(self, X: np.ndarray, A: np.ndarray, horizons=(1.0,), n: int = 200) -> dict:
        """Risk summaries from samples: P(first event = ASCVD and T <= h), etc."""
        M, T = self.sample(X, A, n)
        out = {"mode_samples": M, "T_samples": T,
               "p_ascvd": (M == 0).mean(1), "mean_T": T.mean(1)}
        for h in horizons:
            out[f"risk_ascvd_{h:g}y"] = ((M == 0) & (T <= h)).mean(1)
            out[f"risk_death_{h:g}y"] = ((M == 1) & (T <= h)).mean(1)
        return out


# --------------------------------------------------------------------------- flows
class _FlowCore(_Base):
    """Velocity field v(t, x | s, a, m) plus a mode head p(m | s, a)."""

    def _build(self):
        h = self.cfg.hidden
        self.vel = _mlp(self.d + 1 + N_MODES + 2, h, 1)
        self.mode = _mlp(self.d + 1, h, N_MODES)
        self.vel_t = copy.deepcopy(self.vel)
        self.mode_t = copy.deepcopy(self.mode)
        for p in list(self.vel_t.parameters()) + list(self.mode_t.parameters()):
            p.requires_grad_(False)
        params = list(self.vel.parameters()) + list(self.mode.parameters())
        self.opt = torch.optim.AdamW(params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

    @staticmethod
    def _v(net, t, x, sa, m):
        mo = F.one_hot(m, N_MODES).float()
        return net(torch.cat([sa, mo, t.unsqueeze(-1), x.unsqueeze(-1)], -1)).squeeze(-1)

    def _flow(self, net, x0, sa, m):
        """Euler integration of the flow from base noise x0 (t = 0 -> 1)."""
        x = x0
        k = self.cfg.euler_steps
        for i in range(k):
            t = torch.full_like(x, i / k)
            x = x + self._v(net, t, x, sa, m) / k
        return x

    def _eval_modules(self):
        # predictions use the Polyak-averaged (target) networks
        return {"vel": self.vel_t, "mode": self.mode_t}

    @torch.no_grad()
    def sample(self, X, A, n=200):
        Xs = self.std(X)
        N = len(X)
        sa = _sa(Xs, torch.as_tensor(A)).repeat_interleave(n, 0)
        p = F.softmax(self.mode_t(_sa(Xs, torch.as_tensor(A))), -1)
        m = torch.multinomial(p, n, replacement=True).reshape(-1)
        x0 = torch.randn(N * n)
        Z = self._flow(self.vel_t, x0, sa, m).numpy() * self.cfg.time_scale
        T = from_return(Z, self.cfg.discount)
        return m.reshape(N, n).numpy(), T.reshape(N, n)


class PCBFFlow(_FlowCore):
    name = "pcbf"

    def fit(self, data: EventData, val: EventData | None = None) -> "PCBFFlow":
        cfg = self.cfg
        self._setup(data, val)
        self._build()
        rows, cont, X2, A2 = data.td_arrays(cfg.use_censored)
        if len(rows) == 0:
            raise ValueError("no transitions or events to learn from")
        Xs, Xs2 = self.std(data.X), self.std(X2)
        A, A2 = torch.as_tensor(data.A), torch.as_tensor(A2)
        r_np, g_np = step_reward(data.R, cfg.discount)
        Rr = torch.as_tensor(r_np / cfg.time_scale, dtype=torch.float32)
        G = torch.as_tensor(g_np, dtype=torch.float32)
        cont = torch.as_tensor(cont)
        evt_mode = torch.as_tensor(np.clip(mode_of(data.kind), 0, None))
        for step in range(cfg.steps):
            b = torch.as_tensor(self.rng.choice(rows, size=min(cfg.batch, len(rows)), replace=len(rows) < cfg.batch))
            sa = _sa(Xs[b], A[b])
            sa2 = _sa(Xs2[b], A2[b])
            is_tr = cont[b]
            with torch.no_grad():
                p_next = F.softmax(self.mode_t(sa2), -1)
                p_tgt = torch.where(is_tr.unsqueeze(-1), p_next, F.one_hot(evt_mode[b], N_MODES).float())
                m = torch.where(is_tr, torch.multinomial(p_tgt, 1).squeeze(-1), evt_mode[b])
                x0 = torch.randn(len(b))
                t = torch.rand(len(b))
                Xn = self._flow(self.vel_t, x0, sa2, m)               # successor return, same noise
                Zn = (1 - t) * x0 + t * Xn                             # successor path
                c = self._v(self.vel_t, t, Zn, sa2, m) - (Xn - x0)     # control variate
                r, g = Rr[b], G[b]
                # PCBF coupled path with per-step discount g = exp(-kappa R):
                #   Z^s_t = t r + g Z^{s'}_t + (1 - t)(1 - g) x0
                # terminal rows: straight path from x0 to r. The control variate is
                # scaled by g so it fades when the successor carries little weight.
                Zs = torch.where(is_tr, t * r + g * Zn + (1 - t) * (1 - g) * x0, (1 - t) * x0 + t * r)
                u = torch.where(is_tr, r + g * Xn - x0 + cfg.lam * g * c, r - x0)
            loss_v = F.mse_loss(self._v(self.vel, t, Zs, sa, m), u)
            loss_m = _soft_ce(self.mode(sa), p_tgt)
            loss = loss_v + loss_m
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            _polyak(self.vel_t, self.vel, cfg.tau)
            _polyak(self.mode_t, self.mode, cfg.tau)
            self.history.append(loss.item())
            self._checkpoint(step)
            if cfg.verbose and step % 500 == 0:
                print(f"  [{self.name}] step {step} loss {float(loss):.4f}", flush=True)
        self._restore_best()
        return self


class MCFlow(_FlowCore):
    name = "mc_flow"

    def fit(self, data: EventData, val: EventData | None = None) -> "MCFlow":
        cfg = self.cfg
        self._setup(data, val)
        self._build()
        G, M = data.mc_targets()
        rows = np.flatnonzero(M >= 0)
        if len(rows) == 0:
            raise ValueError("no complete returns (every chain is censored)")
        Xs = self.std(data.X)
        A = torch.as_tensor(data.A)
        Gt = torch.as_tensor(to_return(np.nan_to_num(G), cfg.discount) / cfg.time_scale, dtype=torch.float32)
        Mt = torch.as_tensor(np.clip(M, 0, None))
        for step in range(cfg.steps):
            b = torch.as_tensor(self.rng.choice(rows, size=min(cfg.batch, len(rows)), replace=len(rows) < cfg.batch))
            sa = _sa(Xs[b], A[b])
            x0 = torch.randn(len(b))
            t = torch.rand(len(b))
            g = Gt[b]
            Zs = (1 - t) * x0 + t * g
            loss = F.mse_loss(self._v(self.vel, t, Zs, sa, Mt[b]), g - x0) + F.cross_entropy(self.mode(sa), Mt[b])
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            _polyak(self.vel_t, self.vel, cfg.tau)
            _polyak(self.mode_t, self.mode, cfg.tau)
            self.history.append(loss.item())
            self._checkpoint(step)
        self._restore_best()
        return self


# --------------------------------------------------------------------------- expected TD
class ExpectedTD(_Base):
    name = "expected_td"

    def fit(self, data: EventData, val: EventData | None = None) -> "ExpectedTD":
        cfg = self.cfg
        self._setup(data, val)
        self.net = _mlp(self.d + 1, cfg.hidden, 1 + N_MODES)
        self.net_t = copy.deepcopy(self.net)
        for p in self.net_t.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        rows, cont, X2, A2 = data.td_arrays(cfg.use_censored)
        if len(rows) == 0:
            raise ValueError("no transitions or events to learn from")
        Xs, Xs2 = self.std(data.X), self.std(X2)
        A, A2 = torch.as_tensor(data.A), torch.as_tensor(A2)
        r_np, g_np = step_reward(data.R, cfg.discount)
        Rr = torch.as_tensor(r_np / cfg.time_scale, dtype=torch.float32)
        G = torch.as_tensor(g_np, dtype=torch.float32)
        cont = torch.as_tensor(cont)
        evt_mode = torch.as_tensor(np.clip(mode_of(data.kind), 0, None))
        for step in range(cfg.steps):
            b = torch.as_tensor(self.rng.choice(rows, size=min(cfg.batch, len(rows)), replace=len(rows) < cfg.batch))
            is_tr = cont[b]
            with torch.no_grad():
                o2 = self.net_t(_sa(Xs2[b], A2[b]))
                mu2 = F.softplus(o2[:, 0])
                y = torch.where(is_tr, Rr[b] + G[b] * mu2, Rr[b])
                p_tgt = torch.where(is_tr.unsqueeze(-1), F.softmax(o2[:, 1:], -1),
                                    F.one_hot(evt_mode[b], N_MODES).float())
            o = self.net(_sa(Xs[b], A[b]))
            loss = F.mse_loss(F.softplus(o[:, 0]), y) + _soft_ce(o[:, 1:], p_tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            _polyak(self.net_t, self.net, cfg.tau)
            self.history.append(loss.item())
            self._checkpoint(step)
        self._restore_best()
        return self

    def _eval_modules(self):
        return {"net": self.net_t}

    @torch.no_grad()
    def sample(self, X, A, n=200):
        o = self.net_t(_sa(self.std(X), torch.as_tensor(A)))
        mu = (F.softplus(o[:, 0]) * self.cfg.time_scale).numpy().astype(np.float64)
        p = F.softmax(o[:, 1:], -1)
        m = torch.multinomial(p, n, replacement=True).numpy()
        # exponential T with rate lam has E[Z] = 1 / (lam + kappa)
        lam = np.clip(1.0 / np.clip(mu, 1e-6, None) - self.cfg.discount, 1e-4, None)
        T = self.rng.exponential(1.0, size=(len(X), n)) / lam[:, None]
        return m, T


# --------------------------------------------------------------------------- direct survival
class DTHazard(_Base):
    """Discrete-time competing-risk hazards with the censored likelihood."""
    name = "dt_hazard"

    def __init__(self, cfg: TrainConfig | None = None, bin_years: float = 0.25, max_years: float = 10.0):
        super().__init__(cfg)
        self.w = bin_years
        self.B = int(math.ceil(max_years / bin_years))

    def fit(self, data: EventData, val: EventData | None = None) -> "DTHazard":
        cfg = self.cfg
        self._setup(data, val)
        T, S = data.observed_times()
        b_idx = np.minimum((T / self.w).astype(np.int64), self.B)  # bin of event / censoring
        status = np.where(b_idx >= self.B, -1, S)                   # beyond the grid -> censored at its end
        b_idx = np.minimum(b_idx, self.B)
        self.net = _mlp(self.d + 1, cfg.hidden, self.B * (1 + N_MODES))
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        Xs = self.std(data.X)
        A = torch.as_tensor(data.A)
        bt = torch.as_tensor(b_idx)
        st = torch.as_tensor(status)
        grid = torch.arange(self.B)
        n = len(data)
        for step in range(cfg.steps):
            b = torch.as_tensor(self.rng.choice(n, size=min(cfg.batch, n), replace=n < cfg.batch))
            logp = F.log_softmax(self.net(_sa(Xs[b], A[b])).reshape(len(b), self.B, 1 + N_MODES), -1)
            surv_mask = (grid.unsqueeze(0) < bt[b].unsqueeze(1)).float()     # survived these bins
            ll = (logp[:, :, 0] * surv_mask).sum(1)
            ev = st[b] >= 0
            bb = bt[b].clamp_max(self.B - 1)
            ll_ev = logp[torch.arange(len(b)), bb, (st[b].clamp_min(0) + 1)]
            ll = ll + torch.where(ev, ll_ev, torch.zeros_like(ll_ev))
            loss = -ll.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.history.append(loss.item())
            self._checkpoint(step)
        self._restore_best()
        return self

    def _eval_modules(self):
        return {"net": self.net}

    @torch.no_grad()
    def _probs(self, X, A):
        p = F.softmax(self.net(_sa(self.std(X), torch.as_tensor(A))).reshape(len(X), self.B, 1 + N_MODES), -1)
        return p.numpy()

    def sample(self, X, A, n=200):
        p = self._probs(X, A)                                   # (N, B, 3)
        surv = np.cumprod(np.concatenate([np.ones((len(X), 1)), p[:, :-1, 0]], 1), 1)  # P(alive at bin start)
        inc = surv[:, :, None] * p[:, :, 1:]                    # (N, B, 2) P(event of mode in bin)
        flat = inc.reshape(len(X), -1)
        tail = np.clip(1 - flat.sum(1, keepdims=True), 0, 1)    # no event within the grid
        probs = np.concatenate([flat, tail], 1)
        probs /= probs.sum(1, keepdims=True)
        M = np.empty((len(X), n), dtype=np.int64)
        T = np.empty((len(X), n))
        for i in range(len(X)):
            k = self.rng.choice(probs.shape[1], size=n, p=probs[i])
            in_grid = k < flat.shape[1]
            bins, modes = np.divmod(k, N_MODES)
            T[i] = np.where(in_grid, (bins + self.rng.random(n)) * self.w,
                            self.B * self.w + self.rng.exponential(self.B * self.w, n))
            # beyond the grid the mode is unknown: split by the last bin's ratio
            last = p[i, -1, 1:] / max(p[i, -1, 1:].sum(), 1e-9)
            M[i] = np.where(in_grid, modes, self.rng.choice(N_MODES, size=n, p=last))
        return M, T


MODELS = {"pcbf": PCBFFlow, "mc_flow": MCFlow, "expected_td": ExpectedTD, "dt_hazard": DTHazard}


def make_model(name: str, cfg: TrainConfig) -> _Base:
    variants = {"pcbf_lam0": {"lam": 0.0}, "pcbf_nocens": {"use_censored": False},
                "pcbf_nodisc": {"discount": 0.0},
                "expected_td_nocens": {"use_censored": False}}
    if name in variants:
        c = copy.copy(cfg)
        for k, v in variants[name].items():
            setattr(c, k, v)
        m = (ExpectedTD if name.startswith("expected") else PCBFFlow)(c)
        m.name = name
        return m
    return MODELS[name](cfg)
