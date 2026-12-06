# Direction A: event distributions from longitudinal EHR, then statin prompts

Status 2026-12-06: code, tests, synthetic study (known truth) and a MIMIC-IV
Demo pipeline check. No full MIMIC-IV run yet (credentialed access pending).
AI coding assistant (Claude) wrote most of this code under the author's direction.

## Idea

A patient at an index date (the discharge of an admission, with every earlier
record available) is a state. Making a diagnosis is an event. From each state
we learn the joint distribution of the first event (acute ASCVD admission or
death) and the time until it. Consecutive admissions of the same patient give
a Bellman recursion, so the distribution can be learned by TD from fragments
that never reach an event (censored patients), as in the GVF prognostics paper
(Yan, Sarabi, Zou, Xu, arXiv:2607.22268). The learner is a PCBF flow
(Path-Coupled Bellman Flows, Xu, Zou, Yang, Yan, ICML 2026, arXiv:2605.08253).
The learned distribution then drives an action: prompt the clinician to start a
statin, with a chance constraint ("barrier") on predicted untreated 1-year risk.

## Method (as implemented)

- **Return**: discounted survival time Z = (1 - exp(-kappa T)) / kappa with
  kappa = 0.5 per year (the survival-time GVF). Bellman: Z_s = r + g Z_s' with
  r = (1 - exp(-kappa R)) / kappa and g = exp(-kappa R) over a gap of R years.
  T is recovered exactly from each sample of Z (monotone map).
- **PCBF target**: shared base noise x0 for the current and successor flows;
  current path Z^s_t = t r + g Z^{s'}_t + (1 - t)(1 - g) x0; velocity target
  r + g X' - x0 + lambda g [v_target(t, Z^{s'}_t) - (X' - x0)], lambda = 0.5.
  Terminal rows (event observed) use the straight path to r.
- **Event mode** (ASCVD vs death): a second head trained by TD on soft targets;
  the flow is conditioned on the mode so (m, T) follows the joint recursion.
- **Action**: Z(s, a) = distribution if action a (statin at this discharge) is
  taken now and logged practice follows (SARSA-style evaluation).
- **Censored rows**: a censored row with R > 0 continues to a virtual successor
  (same state, age and years-in-care advanced by R, same action). Without this,
  TD keeps only rows whose next step happened before censoring and biases times
  short.
- **Baselines**: expected TD (mean return + exponential), MC flow (complete
  cases only), and a censoring-aware discrete-time competing-risk hazard model
  (direct, no bootstrapping). Every method picks its checkpoint by the same
  censoring-aware validation score on held-out training patients.

## Synthetic study (mimic/events/run_synthetic.py)

Simulator (all formulas in simulate.py): constant hazards between visits given
the state; latent "unstable" flag (5x ASCVD hazard) seen through a noisy marker;
logged statin start depends on observed features only; statin hazard ratio 0.6;
administrative censoring after U(0.5, c_max) years. 2,000 training patients
(20% for checkpoint selection), 1,000 uncensored test patients scored at their
first visit, 3 seeds per setting (seeds 1-3; seed 0 was used to choose
kappa = 0.5 and 3,000 steps). Oracle risks by Monte Carlo from the latent state.

MAE of predicted untreated 1-year ASCVD risk vs. the oracle (mean over 3 seeds):

| max follow-up | marker sd | PCBF | PCBF, censored rows dropped | expected TD | MC flow | discrete-time hazard |
|---|---|---|---|---|---|---|
| 2 y | 0.3 | 0.075 | 0.143 | 0.057 | 0.381 | **0.052** |
| 4 y | 0.3 | **0.051** | 0.056 | 0.054 | 0.298 | 0.058 |
| 8 y | 0.3 | **0.047** | 0.050 | 0.049 | 0.139 | 0.052 |
| 2 y | 1.5 | 0.101 | 0.178 | **0.076** | 0.401 | 0.080 |
| 4 y | 1.5 | 0.074 | 0.081 | **0.070** | 0.313 | 0.079 |
| 8 y | 1.5 | 0.069 | 0.071 | **0.068** | 0.182 | 0.074 |

Full table (Brier, ECE, C-index, CRPS, decisions): `docs/events/synthetic_summary.md`.
Figures: `docs/events/fig_events_accuracy.png`, `docs/events/fig_events_barrier.png`.

What this shows, plainly:

1. Censoring must be handled. Complete-case MC is badly biased (MAE 0.14-0.40),
   and TD without the censored-row continuation is biased under heavy censoring
   (0.143 vs 0.075 at 2-year follow-up).
2. With the continuation, PCBF is about as accurate as the censoring-aware
   direct hazard model at 4-8 years of follow-up, and worse at 2 years.
3. **No distributional advantage here**: expected TD with an exponential time
   distribution is as good or better. That is expected for this simulator,
   where hazards are constant given the state, so the exponential assumption
   is nearly right. A distributional learner can only help where the shape of
   the time distribution matters (see next steps).
4. The PCBF control variate (lambda = 0.5 vs 0) makes no measurable difference.
5. **No method satisfies the barrier**: with eps = 0.15, 9-20% of silent
   decisions have a true untreated risk above eps (the oracle has 0%). A
   threshold on a point estimate of risk does not control the true risk of
   individual patients. At equal alert rates, the direct hazard model has
   fewer violations when the latent risk is nearly observed; all methods are
   similar when it is hidden.

## MIMIC-IV Demo pipeline check (mimic/events/run_mimic.py)

93 patients, 254 states, 154 transitions, 8 acute ASCVD events, 23 deaths, 69
censored chains; statin at discharge in 38% of states. Patient split 60/20/20:
the test set has 25 states with a known 1-year status and 1 ASCVD event within
a year. Every method runs end to end; the numbers (`docs/events/demo_report.json`)
carry no statistical meaning.

## Next steps (not done)

- A simulator where time shape matters and is clinically real: recurrent ASCVD
  risk is highest in the months after an MI and then decays (time since event
  as a hidden or partly observed clock). This is where expected TD's
  exponential assumption should fail; it must be reported with the constant-
  hazard result above, not instead of it.
- A barrier that accounts for estimation uncertainty (ensembles or an upper
  quantile of predicted risk), since point-estimate thresholds violated the
  constraint for every method.
- Full MIMIC-IV (about 1,000+ patients with ASCVD admissions): same commands,
  `--db data/mimic_full.duckdb`; local compute only, no external APIs.
