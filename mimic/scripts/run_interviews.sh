#!/usr/bin/env bash
# Run ON Sol: connect to the Thunder Qwen server, then run conversation-agent interviews on Demo scenarios.
# Usage:  bash mimic/scripts/run_interviews.sh RUN_NAME [run_interviews options]
# e.g.    bash mimic/scripts/run_interviews.sh conv_free --interviewer free
#         bash mimic/scripts/run_interviews.sh conv_voi --policy voi
#         bash mimic/scripts/run_interviews.sh conv_random --policy random --repeats 5
# WORKERS=8 runs 8 interviews in parallel (default 4).
# Demo only: the server is outside Sol, so credentialed MIMIC-IV must never be run through this script.
if [ "${MIMIC_DATASET:-demo}" != "demo" ]; then
    echo "Refusing: this script sends records to a rented server outside Sol (Demo only). MIMIC_DATASET=$MIMIC_DATASET."
    echo "For the full MIMIC-IV use the local servers: bash mimic/scripts/sol_vllm.sh start"
    exit 1
fi
name=${1:?usage: bash mimic/scripts/run_interviews.sh RUN_NAME [run_interviews options]}
shift

# shellcheck disable=SC1091
source "$(dirname "$0")/sol_connect.sh" || exit 1
[ "$SOL_CONNECT_OK" = "1" ] || exit 1

python -m mimic.run_interviews --labels-dir results_mimic/demo --base-url "$MIMIC_BASE_URL" --allow-remote \
    --model qwen3-8b --workers "${WORKERS:-4}" --run-name "$name" "$@"
