#!/usr/bin/env bash
# Run ON Sol (CPU is enough; no GPU): direction A event-time experiments.
#   bash mimic/scripts/events_sol.sh            # tests + Demo pipeline check + synthetic study
#   bash mimic/scripts/events_sol.sh demo       # only the Demo pipeline check
#   bash mimic/scripts/events_sol.sh synthetic  # only the synthetic study
# Better on a compute node than on the login node, e.g.
#   interactive -c 8 -t 0-02:00     (or: salloc -c 8 -t 2:00:00)
# Logs go to ~/events_logs/. Needs torch in the venv (pip install torch, CPU wheel is fine).
cd ~/statin-mimic || exit 1
# shellcheck disable=SC1091
source "/scratch/$USER/venvs/statin/bin/activate"
mkdir -p ~/events_logs
WHAT=${1:-all}
DB=data/mimic_demo.duckdb
if [ ! -f "$DB" ]; then
    python -m mimic.db --hosp-dir "/scratch/$USER/mimic-iv-demo/hosp" --db "$DB"
fi
python -c "import torch" 2>/dev/null || pip install torch

if [ "$WHAT" = all ]; then
    python -m pytest -q mimic/tests/test_events.py 2>&1 | tee ~/events_logs/tests.log | tail -3
fi
if [ "$WHAT" = all ] || [ "$WHAT" = demo ]; then
    python -m mimic.events.cohort --db "$DB" --out-dir results_mimic/events/demo_cohort 2>&1 \
        | tee ~/events_logs/demo_cohort.log
    python -m mimic.events.run_mimic --db "$DB" --out-dir results_mimic/events/demo --steps 2000 2>&1 \
        | tee ~/events_logs/demo_run.log | tail -12
fi
if [ "$WHAT" = all ] || [ "$WHAT" = synthetic ]; then
    JOBS=$(( $(nproc) / 2 )); [ "$JOBS" -lt 1 ] && JOBS=1
    python -m mimic.events.run_synthetic --out-dir results_mimic/events/synthetic --jobs "$JOBS" 2>&1 \
        | tee ~/events_logs/synthetic.log | tail -40
    python -m mimic.events.figures --rows results_mimic/events/synthetic/rows.jsonl \
        --out-dir results_mimic/events/synthetic 2>&1 | tail -3
fi
echo "Done. Results under results_mimic/events/, logs under ~/events_logs/"
