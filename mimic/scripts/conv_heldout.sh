#!/usr/bin/env bash
# Run ON Sol after conv_all.sh: held-out evaluation of the learned question policies.
# Patients are split into 2 folds; each policy is trained on the random-policy logs of one fold and
# tested on the other, for both distributional (+PCBF) and expected FQI. Logs go to ~/conv_logs/.
cd ~/statin-mimic || exit 1
D=results_mimic/demo/interviews
# shellcheck disable=SC1091
source "/scratch/$USER/venvs/statin/bin/activate"
for k in 0 1; do
    for m in distributional expected; do
        python -m mimic.conversation.offline_q --steps $D/conv_random/steps.csv --method $m \
            --folds 2 --fold $k --out $D/conv_random/q_${m}_fold$k.json
        bash mimic/scripts/run_interviews.sh heldout_${m}_fold$k --policy fqi \
            --q-model $D/conv_random/q_${m}_fold$k.json --folds 2 --fold $k 2>&1 \
            | tee ~/conv_logs/heldout_${m}_fold$k.log | tail -16
    done
    bash mimic/scripts/run_interviews.sh heldout_voi_fold$k --policy voi --folds 2 --fold $k 2>&1 \
        | tee ~/conv_logs/heldout_voi_fold$k.log | tail -16
done
echo "Done. Summaries: grep -A14 '^Overall' ~/conv_logs/heldout_*.log"
