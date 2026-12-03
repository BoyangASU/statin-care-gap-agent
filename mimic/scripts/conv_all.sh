#!/usr/bin/env bash
# Run ON Sol, inside tmux: all conversation-agent experiments on the Demo through the Thunder server,
# then train the distributional RL + PCBF policy and run it. Logs go to ~/conv_logs/.
#   tmux new -s conv
#   bash mimic/scripts/conv_all.sh   (STOP=1: stop the Thunder instance at the end; SKIP_FREE=1: conv_free already done)
cd ~/statin-mimic || exit 1
mkdir -p ~/conv_logs
run() { echo "=== $1 ($(date +%H:%M))"; bash mimic/scripts/run_interviews.sh "$@" 2>&1 | tee ~/conv_logs/"$1".log | tail -25; }

[ "${SKIP_FREE:-0}" = "1" ] || run conv_free --interviewer free
run conv_voi --policy voi
run conv_ask_all --policy ask_all
run conv_random --policy random --repeats 5

# shellcheck disable=SC1091
source "/scratch/$USER/venvs/statin/bin/activate"
python -m mimic.conversation.offline_q --steps results_mimic/demo/interviews/conv_random/steps.csv \
    2>&1 | tee ~/conv_logs/train.log
run conv_dfqi --policy fqi --q-model results_mimic/demo/interviews/conv_random/q_model.json

echo "=== all done ($(date +%H:%M)). Summaries: grep -A14 '^Overall' ~/conv_logs/*.log"
[ "${STOP:-0}" = "1" ] && tnr stop 0
