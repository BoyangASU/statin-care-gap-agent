"""Direction A: event distributions from longitudinal EHR, then actions.

A patient at an index date (the discharge of an admission, using all earlier
records) is a state. From that state we learn the joint distribution of
(first event type, time to it), where the events are an acute ASCVD admission
or death, with a distributional Bellman recursion over consecutive admissions
of the same patient (a general value function of the hitting time). The flow
learner follows PCBF (Path-Coupled Bellman Flows). The learned distribution
then drives a statin-prompt decision with a chance constraint on 1-year risk.

Modules:
    data.py       state/transition container shared by real and synthetic data
    cohort.py     MIMIC-IV (Demo or full) -> states and transitions
    simulate.py   synthetic longitudinal patients with known ground truth
    models.py     PCBF hitting-time flow (TD), Monte-Carlo flow, expected TD
    metrics.py    Brier, CRPS, C-index, calibration
    decide.py     statin-prompt policies and their evaluation
    run_synthetic.py, run_mimic.py   command-line experiments
"""
