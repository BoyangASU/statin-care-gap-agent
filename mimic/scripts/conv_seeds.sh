#!/usr/bin/env bash
# Run ON the Sol GPU node, after sol_vllm.sh start. Repeats the conversation-agent experiments with several
# independent seeds, so that the paper can give means and 95% confidence intervals instead of one run.
# Normally started by conv_seeds_all.sh (one lane per GPU); by hand:
#   PORT=8001 SEEDS="1 4 7 10" bash mimic/scripts/conv_seeds.sh
#
# What one seed s means: a NEW random-exploration log (random policy, 5 episodes per scenario, policy seed s),
# NEW learned policies trained on it, and a NEW LLM run of every method (temperature 0.7). The 35 Demo
# scenarios and the 2 patient folds stay the same as in the paper. Per seed, under
# <labels dir>/interviews/seeds/s<s>/ (results_mimic/demo, or results_mimic/full with MIMIC_DATASET=full):
#   plain patients   random (training log), heldout_{dist,expected,nobarrier}_fold{0,1} (trained on the other
#                    fold), voi, ask_all, free (no training, run on all 35 = the same as pooling the 2 folds),
#                    insample_{dist,expected} (trained on all 35)
#   hard patients    hard_random, hard_{voi,ask_all,free}, hard_transfer_fold{0,1} (policy from the plain log),
#                    hard_{dist,expected}_fold{0,1} (trained on the hard log)
#   datasize         (not in the default PHASES) random20 log (20 episodes per scenario), policy trained on the
#                    first 2, 5, 10, 20 episodes per scenario: ds_rep{2,5,10,20}_fold{0,1}
#   datasize50       (not in the default PHASES) random50 log, policies on 30 and 50 episodes: ds_rep{30,50}_fold*
#   eps              (not in the default PHASES) barrier sweep eps 0.01, 0.2, 0.5: heldout_eps*_fold{0,1}
#   hard2            (not in the default PHASES) the same as hard with the faithful harder patient
#                    (--patient-style hard_v2, which never invents numbers or side effects): hard2_*
#   confirm          (plain patients, with the extra "confirm" action: re-ask a topic whose answer changed the
#                    record) c_random, c_heldout_{dist,expected,nobarrier}_fold{0,1}, c_voi_confirm
# All plain runs of every seed come first, then the hard runs, then the confirm runs. Every run is skipped if its summary.json exists,
# so the script can simply be started again after a disconnect or a crash.
#
# Options: PHASES="plain hard confirm" (default) or e.g. PHASES=plain; WORKERS=16 parallel interviews per server.
# Dry run without a GPU (scripted patient and speaker, no free interviewer, results in interviews/seeds_scripted):
#   BACKEND=scripted SEEDS="1 2" bash mimic/scripts/conv_seeds.sh
cd "${REPO:-$HOME/statin-mimic}" || exit 1
# shellcheck disable=SC1091
[ -f "/scratch/$USER/venvs/statin/bin/activate" ] && source "/scratch/$USER/venvs/statin/bin/activate"
BACKEND=${BACKEND:-openai}
TAG=seeds; [ "$BACKEND" = scripted ] && TAG=seeds_scripted
PORT=${PORT:-8001}
SEEDS=${SEEDS:-"1 2 3 4 5 6 7 8 9 10"}
PHASES=${PHASES:-"plain hard confirm"}
WORKERS=${WORKERS:-16}
URL=http://127.0.0.1:$PORT/v1
export OPENAI_API_KEY=EMPTY
# MIMIC_DATASET=full: scenarios from the full MIMIC-IV labels (results_mimic/full); LABELS_DIR overrides.
L=${LABELS_DIR:-$(python -c "from mimic.datasets import default_labels_dir as d; print(d())")}
[ -f "$L/labels.csv" ] || { echo "No $L/labels.csv; build it first: python -m mimic.build_labels"; exit 1; }
D=$L/interviews/$TAG
LOGDIR=~/conv_logs/$TAG
[ "${MIMIC_DATASET:-demo}" = demo ] || LOGDIR=~/conv_logs/${MIMIC_DATASET}_$TAG
mkdir -p "$D" "$LOGDIR"

healthy() { [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "127.0.0.1:$PORT/health")" = "200" ]; }
wait_server() {   # wait up to 10 minutes for the server, otherwise stop the lane
    [ "$BACKEND" = scripted ] && return 0
    for _ in $(seq 1 60); do healthy && return 0; sleep 10; done
    echo "!!! server on port $PORT is not answering; stopping this lane. Restart it with: bash mimic/scripts/sol_vllm.sh start"
    exit 1
}

run() {           # run SEED NAME [run_interviews options]
    local s=$1 name=$2; shift 2
    local dir=$D/s$s/$name log=$LOGDIR/s${s}_${name}.log
    if [ -s "$dir/summary.json" ]; then return; fi
    for attempt in 1 2; do
        wait_server
        echo "=== s$s $name (port $PORT, $(date '+%m-%d %H:%M'))"
        if [ "$BACKEND" = scripted ]; then
            [[ " $* " == *" --interviewer free "* ]] && return     # the free interviewer needs the LLM
            python -m mimic.run_interviews --labels-dir $L --backend scripted --workers 1 \
                --policy-seed "$s" --run-name "$TAG/s$s/$name" "$@" > "$log" 2>&1
        else
            python -m mimic.run_interviews --labels-dir $L --base-url "$URL" --model qwen3-8b --workers "$WORKERS" \
                --policy-seed "$s" --run-name "$TAG/s$s/$name" "$@" > "$log" 2>&1
        fi
        # keep the run only if it is complete; otherwise try once more from scratch
        if [ -s "$dir/summary.json" ] && grep -q '"failed_interviews": 0' "$dir/summary.json"; then
            grep -E 'category_correct_after|severe_errors_after|mean_questions' "$dir/summary.json" | tr -d ' \n'; echo
            return
        fi
        echo "--- s$s $name incomplete (attempt $attempt), see $log"
        [ $attempt = 1 ] && rm -rf "$dir"
    done
}

train() {         # train OUT STEPS [offline_q options]
    local out=$1 steps=$2; shift 2
    [ -s "$out" ] && return
    if [ ! -s "$steps" ]; then echo "--- no $steps, cannot train $out"; return; fi
    python -m mimic.conversation.offline_q --steps "$steps" --out "$out" "$@" | tail -1
}

plain() {
    local s=$1 R=$D/s$1/random
    run "$s" random --policy random --repeats 5
    for k in 0 1; do
        train $R/q_dist_fold$k.json $R/steps.csv --folds 2 --fold $k
        train $R/q_expected_fold$k.json $R/steps.csv --folds 2 --fold $k --method expected
        train $R/q_nobarrier_fold$k.json $R/steps.csv --folds 2 --fold $k --eps-severe 1.0
        for m in dist expected nobarrier; do
            [ -s $R/q_${m}_fold$k.json ] && run "$s" heldout_${m}_fold$k --policy fqi \
                --q-model $R/q_${m}_fold$k.json --folds 2 --fold $k
        done
    done
    run "$s" voi --policy voi
    run "$s" ask_all --policy ask_all
    run "$s" free --interviewer free
    train $R/q_dist_all.json $R/steps.csv
    train $R/q_expected_all.json $R/steps.csv --method expected
    for m in dist expected; do
        [ -s $R/q_${m}_all.json ] && run "$s" insample_$m --policy fqi --q-model $R/q_${m}_all.json
    done
}

hard() {          # hard SEED [STYLE PREFIX]: harder simulated patients (default: the paper's "hard" style)
    local s=$1 style=${2:-hard} p=${3:-hard} R=$D/s$1/random
    local H=$D/s$1/${p}_random h=(--patient-style "$style")
    run "$s" ${p}_random --policy random --repeats 5 "${h[@]}"
    run "$s" ${p}_voi --policy voi "${h[@]}"
    run "$s" ${p}_ask_all --policy ask_all "${h[@]}"
    run "$s" ${p}_free --interviewer free "${h[@]}"
    for k in 0 1; do
        [ -s $R/q_dist_fold$k.json ] && run "$s" ${p}_transfer_fold$k --policy fqi \
            --q-model $R/q_dist_fold$k.json --folds 2 --fold $k "${h[@]}"
        train $H/q_dist_fold$k.json $H/steps.csv --folds 2 --fold $k
        train $H/q_expected_fold$k.json $H/steps.csv --folds 2 --fold $k --method expected
        for m in dist expected; do
            [ -s $H/q_${m}_fold$k.json ] && run "$s" ${p}_${m}_fold$k --policy fqi \
                --q-model $H/q_${m}_fold$k.json --folds 2 --fold $k "${h[@]}"
        done
    done
}

hard2() {         # the faithful harder patient (patient.HARD_RULES_V2): runs hard2_*
    hard "$1" hard_v2 hard2
}

confirm() {
    local s=$1 C=$D/s$1/c_random
    run "$s" c_random --policy random --repeats 5 --confirm
    for k in 0 1; do
        train $C/q_dist_fold$k.json $C/steps.csv --folds 2 --fold $k
        train $C/q_expected_fold$k.json $C/steps.csv --folds 2 --fold $k --method expected
        train $C/q_nobarrier_fold$k.json $C/steps.csv --folds 2 --fold $k --eps-severe 1.0
        for m in dist expected nobarrier; do
            [ -s $C/q_${m}_fold$k.json ] && run "$s" c_heldout_${m}_fold$k --policy fqi --confirm \
                --q-model $C/q_${m}_fold$k.json --folds 2 --fold $k
        done
    done
    run "$s" c_voi_confirm --policy voi_confirm --confirm
}

datasize() {      # does the learned policy close the gap to VOI with more exploration data?
    local s=$1 R=$D/s$1/random20
    run "$s" random20 --policy random --repeats 20
    for m in 2 5 10 20; do
        for k in 0 1; do
            train $R/q_rep${m}_fold$k.json $R/steps.csv --folds 2 --fold $k --max-repeat $m
            [ -s $R/q_rep${m}_fold$k.json ] && run "$s" ds_rep${m}_fold$k --policy fqi \
                --q-model $R/q_rep${m}_fold$k.json --folds 2 --fold $k
        done
    done
}

datasize50() {    # the data-size curve further out: 50 random episodes per scenario, policies on 30 and 50
    local s=$1 R=$D/s$1/random50
    run "$s" random50 --policy random --repeats 50
    for m in 30 50; do
        for k in 0 1; do
            train $R/q_rep${m}_fold$k.json $R/steps.csv --folds 2 --fold $k --max-repeat $m
            [ -s $R/q_rep${m}_fold$k.json ] && run "$s" ds_rep${m}_fold$k --policy fqi \
                --q-model $R/q_rep${m}_fold$k.json --folds 2 --fold $k
        done
    done
}

eps() {           # PCBF barrier sweep on the main random log (eps 0.05 = heldout_dist, 1.0 = heldout_nobarrier)
    local s=$1 R=$D/s$1/random
    for e in 0.01 0.2 0.5; do
        for k in 0 1; do
            train $R/q_eps${e}_fold$k.json $R/steps.csv --folds 2 --fold $k --eps-severe $e
            [ -s $R/q_eps${e}_fold$k.json ] && run "$s" heldout_eps${e}_fold$k --policy fqi \
                --q-model $R/q_eps${e}_fold$k.json --folds 2 --fold $k
        done
    done
}

echo "Lane on port $PORT, seeds: $SEEDS, phases: $PHASES, $WORKERS parallel interviews. Logs: $LOGDIR"
for phase in $PHASES; do
    for s in $SEEDS; do "$phase" "$s"; done
done
echo "=== lane on port $PORT done ($(date '+%m-%d %H:%M')). Summary: python -m mimic.conversation.seeds_summary"
