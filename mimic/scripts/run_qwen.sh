#!/usr/bin/env bash
# Run ON Sol: connect to the Thunder Qwen server, run the agent on the MIMIC-IV Demo, then evaluate.
# Usage:  bash mimic/scripts/run_qwen.sh RUN_NAME [run_agent options]      (default options: --n 10 --k 1)
# e.g.    bash mimic/scripts/run_qwen.sh qwen_smoke2
#         bash mimic/scripts/run_qwen.sh qwen_k3 --n 100 --k 3 --workers 4
# Demo only: the server is outside Sol, so credentialed MIMIC-IV must never be run through this script.
if [ "${MIMIC_DATASET:-demo}" != "demo" ]; then
    echo "Refusing: this script sends records to a rented server outside Sol (Demo only). MIMIC_DATASET=$MIMIC_DATASET."
    echo "For the full MIMIC-IV use the local servers: bash mimic/scripts/sol_vllm.sh start"
    exit 1
fi
name=${1:?usage: bash mimic/scripts/run_qwen.sh RUN_NAME [run_agent options]}
shift
[ $# -eq 0 ] && set -- --n 10 --k 1

# shellcheck disable=SC1091
source "$(dirname "$0")/sol_connect.sh" || exit 1
[ "$SOL_CONNECT_OK" = "1" ] || exit 1

python -m mimic.run_agent --db data/mimic_demo.duckdb --labels-dir results_mimic/demo \
    --backend openai --base-url "$MIMIC_BASE_URL" --model qwen3-8b --allow-remote \
    --run-name "$name" "$@" || exit 1
python -m mimic.evaluate --labels-dir results_mimic/demo --run "$name"
