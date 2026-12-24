#!/usr/bin/env bash
# Run ON Sol, inside tmux, after conv_all.sh and conv_heldout.sh: the remaining Demo experiments for the
# conversation agent, through the Thunder Qwen server. Every step is skipped if its result already exists,
# so the script can be restarted after a disconnect. Logs go to ~/conv_logs/exp_*.log.
#   tmux new -s exp
#   WORKERS=8 bash mimic/scripts/conv_experiments.sh            (all parts)
#   PARTS="eps ablation" bash mimic/scripts/conv_experiments.sh  (only some parts)
#
# Parts (all held-out: trained on one patient fold, tested on the other, pooled over 2 folds):
#   scripted  eps sweep with the scripted patient and speaker (CPU only, no LLM noise)
#   eps       PCBF barrier sweep: eps in 0.01 0.1 0.2 0.5 1.0 (1.0 = distributional, no barrier)
#   ablation  learned policy without the relevant_left feature (the VOI rule's knowledge)
#   repeats   the main held-out comparison twice more, to measure LLM run-to-run noise
#   datasize  trained on 1, 2 and 3 random episodes per scenario instead of 5
#   hard      harder simulated patients: all baselines, new random logs, learned policies,
#             and the policy trained on plain patients (transfer)
cd ~/statin-mimic || exit 1
mkdir -p ~/conv_logs
# shellcheck disable=SC1091
source "/scratch/$USER/venvs/statin/bin/activate"
D=results_mimic/demo/interviews
R=$D/conv_random
PARTS=${PARTS:-"scripted eps ablation repeats datasize hard"}
export WORKERS=${WORKERS:-8}

want() { [[ " $PARTS " == *" $1 "* ]]; }
done_run() { [ -s "$D/$1/summary.json" ]; }
run() {      # run NAME [run_interviews options]: one interview run through Thunder, skipped if done
    local name=$1; shift
    if done_run "$name"; then echo "--- $name already done"; return; fi
    echo "=== $name ($(date +%H:%M))"
    bash mimic/scripts/run_interviews.sh "$name" "$@" 2>&1 | tee ~/conv_logs/exp_"$name".log | grep -A14 '^Overall'
}
train() {    # train OUT STEPS [offline_q options]
    local out=$1 steps=$2; shift 2
    [ -s "$out" ] || python -m mimic.conversation.offline_q --steps "$steps" --out "$out" "$@" | tail -1
}
heldout() {  # heldout TAG STEPS RUNPREFIX [offline_q options] -- [run_interviews options]
    local tag=$1 steps=$2 prefix=$3; shift 3
    local qopts=() ropts=() seen=0
    for x in "$@"; do if [ "$x" = "--" ]; then seen=1; elif [ $seen = 0 ]; then qopts+=("$x"); else ropts+=("$x"); fi; done
    for k in 0 1; do
        train "$(dirname "$steps")/q_${tag}_fold$k.json" "$steps" --folds 2 --fold $k "${qopts[@]}"
        run "${prefix}_fold$k" --policy fqi --q-model "$(dirname "$steps")/q_${tag}_fold$k.json" \
            --folds 2 --fold $k "${ropts[@]}"
    done
}

if want scripted; then
    echo "=== scripted eps sweep (CPU)"
    S=results_mimic/demo/interviews/scripted_random
    [ -s $S/steps.csv ] || python -m mimic.run_interviews --backend scripted --policy random --repeats 5 \
        --run-name scripted_random --workers 1 > ~/conv_logs/exp_scripted_random.log 2>&1
    for e in 0.01 0.05 0.1 0.2 0.5 1.0; do
        for k in 0 1; do
            train $S/q_eps${e}_fold$k.json $S/steps.csv --folds 2 --fold $k --eps-severe "$e"
            done_run scripted_eps${e}_fold$k || python -m mimic.run_interviews --backend scripted --policy fqi \
                --q-model $S/q_eps${e}_fold$k.json --folds 2 --fold $k --run-name scripted_eps${e}_fold$k \
                --workers 1 > ~/conv_logs/exp_scripted_eps${e}_fold$k.log 2>&1
        done
    done
fi

if want eps; then
    for e in 0.01 0.1 0.2 0.5 1.0; do
        heldout "eps$e" $R/steps.csv "heldout_eps$e" --eps-severe "$e"
    done
fi

if want ablation; then
    heldout no_relevant_left $R/steps.csv heldout_norel --drop-features relevant_left
fi

if want repeats; then
    for r in 1 2; do
        for k in 0 1; do
            run heldout_distributional_fold${k}_r$r --policy fqi --q-model $R/q_distributional_fold$k.json --folds 2 --fold $k
            run heldout_expected_fold${k}_r$r --policy fqi --q-model $R/q_expected_fold$k.json --folds 2 --fold $k
            run heldout_voi_fold${k}_r$r --policy voi --folds 2 --fold $k
        done
    done
fi

if want datasize; then
    for m in 1 2 3; do
        heldout "rep$m" $R/steps.csv "heldout_rep$m" --max-repeat "$m"
    done
fi

if want hard; then
    H="--patient-style hard"
    run hard_free --interviewer free $H
    run hard_ask_all --policy ask_all $H
    run hard_random --policy random --repeats 5 $H
    for k in 0 1; do
        run heldout_hard_voi_fold$k --policy voi --folds 2 --fold $k $H
        run heldout_hard_plain_fold$k --policy fqi --q-model $R/q_distributional_fold$k.json --folds 2 --fold $k $H
    done
    heldout distributional $D/hard_random/steps.csv heldout_hard_distributional -- $H
    heldout expected $D/hard_random/steps.csv heldout_hard_expected --method expected -- $H
fi

echo "=== all done ($(date +%H:%M)). Make the figures:  python -m mimic.figures --labels-dir results_mimic/demo"
echo "Stop billing when finished: tnr delete 0"
