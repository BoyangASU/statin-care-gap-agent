#!/usr/bin/env bash
# Run ON the Sol GPU node, after sol_vllm.sh start. Splits the seeds over the GPUs, one tmux session
# (lane0, lane1, ...) per vLLM server, each running conv_seeds.sh for its seeds.
#
#   bash mimic/scripts/conv_seeds_all.sh start     start the lanes (a lane already running is left alone)
#   bash mimic/scripts/conv_seeds_all.sh status    finished runs per seed, and the last line of each lane
#   bash mimic/scripts/conv_seeds_all.sh stop      stop the lanes (vLLM keeps running; start again to resume)
#   bash mimic/scripts/conv_seeds_all.sh pack      summary tables + figure, and ~/seeds_results.tgz with every
#                                                  interviews.jsonl (Demo only, fine to upload to the thread)
#
# Options: NSEEDS=10 (seeds 1..NSEEDS), NGPU (default: all visible GPUs), PHASES="plain hard confirm", WORKERS=16.
CMD=${1:-start}
NSEEDS=${NSEEDS:-10}
# default: one lane per GPU this job can see (same rule as sol_vllm.sh)
if [ -z "${NGPU:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then NGPU=$(tr ',' '\n' <<< "$CUDA_VISIBLE_DEVICES" | grep -c .)
    else NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | grep -c .); fi
    [ "$NGPU" -ge 1 ] 2>/dev/null || NGPU=3
fi
BASE_PORT=${BASE_PORT:-8001}
# MIMIC_DATASET=full: the full MIMIC-IV scenarios (results_mimic/full); LABELS_DIR overrides the folder.
DS=${MIMIC_DATASET:-demo}
# shellcheck disable=SC1091
[ -f "/scratch/$USER/venvs/statin/bin/activate" ] && source "/scratch/$USER/venvs/statin/bin/activate"
L=${LABELS_DIR:-$(cd ~/statin-mimic && python -c "from mimic.datasets import default_labels_dir as d; print(d())")}
D=~/statin-mimic/$L/interviews/seeds
case "$L" in /*) D=$L/interviews/seeds ;; esac
PLAIN_RUNS=12   # random, 3 held-out methods x 2 folds, voi, ask_all, free, 2 in-sample
HARD_RUNS=10    # hard_random, voi, ask_all, free, transfer x 2, dist x 2, expected x 2
CONF_RUNS=8     # c_random, c_heldout 3 methods x 2 folds, c_voi_confirm
HARD2_RUNS=10   # as HARD_RUNS, faithful harder patient (PHASES=hard2)
DS_RUNS=14      # random20 + 4 sizes x 2 folds (PHASES=datasize), random50 + 2 sizes x 2 folds (datasize50)
EPS_RUNS=6      # 3 eps x 2 folds (PHASES=eps)

mkdir -p ~/conv_logs
case "$CMD" in
start)
    for g in $(seq 0 $((NGPU - 1))); do
        seeds=""
        for s in $(seq 1 "$NSEEDS"); do [ $(((s - 1) % NGPU)) = "$g" ] && seeds="$seeds $s"; done
        if tmux has-session -t "lane$g" 2>/dev/null; then echo "lane$g is already running."; continue; fi
        tmux new-session -d -s "lane$g" "MIMIC_DATASET=$DS LABELS_DIR='$L' PORT=$((BASE_PORT + g)) SEEDS='${seeds# }' PHASES='${PHASES:-plain hard confirm}' \
            WORKERS=${WORKERS:-16} bash ~/statin-mimic/mimic/scripts/conv_seeds.sh 2>&1 | tee -a ~/conv_logs/lane$g.log"
        echo "lane$g: port $((BASE_PORT + g)), seeds${seeds}"
    done
    echo "Watch a lane: tmux attach -t lane0   (leave it with Ctrl+b then d)"
    ;;
status)
    printf "%-6s %-12s %-12s %-12s %-12s %-12s %-12s\n" seed plain_runs hard_runs confirm_runs hard2_runs datasize eps
    for s in $(seq 1 "$NSEEDS"); do
        all=$(find "$D/s$s" -maxdepth 2 -name summary.json 2>/dev/null)
        h=$(grep -c '/hard_' <<< "$all"); c=$(grep -c '/c_' <<< "$all"); h2=$(grep -c '/hard2_' <<< "$all")
        ds=$(grep -c -e '/random20/' -e '/random50/' -e '/ds_rep' <<< "$all"); ep=$(grep -c '/heldout_eps' <<< "$all")
        p=$(grep -vc -e '/hard_' -e '/c_' -e '/hard2_' -e '/random20/' -e '/random50/' -e '/ds_rep' -e '/heldout_eps' <<< "$all")
        [ -z "$all" ] && p=0
        printf "%-6s %-12s %-12s %-12s %-12s %-12s %-12s\n" "$s" "$p/$PLAIN_RUNS" "$h/$HARD_RUNS" "$c/$CONF_RUNS" \
            "$h2/$HARD2_RUNS" "$ds/$DS_RUNS" "$ep/$EPS_RUNS"
    done
    for g in $(seq 0 $((NGPU - 1))); do
        state=stopped; tmux has-session -t "lane$g" 2>/dev/null && state=running
        echo "lane$g ($state): $(grep -E '^(===|---|!!!)' ~/conv_logs/lane$g.log 2>/dev/null | tail -1)"
    done
    ;;
stop)
    for g in $(seq 0 $((NGPU - 1))); do tmux kill-session -t "lane$g" 2>/dev/null && echo "stopped lane$g"; done
    pkill -u "$USER" -f "mimic.run_interviews" 2>/dev/null || true
    ;;
pack)
    cd ~/statin-mimic || exit 1
    # shellcheck disable=SC1091
    source "/scratch/$USER/venvs/statin/bin/activate"
    python -m mimic.conversation.seeds_summary --labels-dir "$L" | tail -40
    if [ "$DS" != demo ]; then      # transcripts of credentialed data are not packed for sharing
        echo "Full MIMIC-IV: tables and figures are in $L/interviews; interviews.jsonl stays on Sol (not packed)."
    else
        tar czf ~/seeds_results.tgz -C "$L/interviews" seeds
        ls -lh ~/seeds_results.tgz
    fi
    ;;
*)
    echo "usage: bash mimic/scripts/conv_seeds_all.sh start|status|stop|pack"; exit 1 ;;
esac
