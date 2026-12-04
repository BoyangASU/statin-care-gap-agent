#!/usr/bin/env bash
# Run ON the Thunder GPU machine. Installs vLLM once, then starts Qwen3-8B in a tmux session named
# "vllm" (log in ~/vllm.log) and waits until it answers. Safe to run again: it does nothing if the
# server is already up, and restarts it if it is stuck or was suspended with Ctrl+Z.
#
# Get it onto a Thunder machine (the repository is public):
#   curl -fsSL https://raw.githubusercontent.com/BoyangASU/statin-care-gap-agent/claude/project-thread-e5bipv/mimic/scripts/thunder_server.sh -o ~/thunder_server.sh
#   bash ~/thunder_server.sh
#
# The API key lives on Sol in ~/.vllm_key. On a new machine this script asks you to paste it once
# (on Sol: cat ~/.vllm_key). RESET_KEY=1 bash ~/thunder_server.sh asks again and restarts the server.
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3-8B}
SERVED=${SERVED:-qwen3-8b}
PORT=${PORT:-8000}
KEY_FILE=~/vllm_key.txt
VENV=~/vllm-env

healthy() { [ "$(curl -s -o /dev/null -w '%{http_code}' "localhost:$PORT/health")" = "200" ]; }

stop_server() {
    pkill -CONT -f "vllm serve" 2>/dev/null || true      # wake a server suspended with Ctrl+Z
    pkill -f "vllm serve" 2>/dev/null || true
    tmux kill-session -t vllm 2>/dev/null || true
    sleep 5
    pkill -9 -f "vllm serve" 2>/dev/null || true
}

# 1. tmux and vLLM (first time only)
if ! command -v tmux >/dev/null; then
    sudo apt-get update -qq && sudo apt-get install -y -qq tmux
fi
if [ ! -x "$VENV/bin/vllm" ]; then
    echo "Installing vLLM (3-5 minutes, first time only) ..."
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q -U pip
    "$VENV/bin/pip" install -q vllm
fi

# 2. API key (the same one as ~/.vllm_key on Sol)
if [ "${RESET_KEY:-0}" = "1" ] || [ ! -s "$KEY_FILE" ]; then
    read -r -s -p "Paste the key from Sol (run 'cat ~/.vllm_key' there; it will not be shown): " k; echo
    k=${k#KEY=}
    if [ ${#k} -lt 16 ]; then echo "That key looks too short; nothing changed."; exit 1; fi
    echo "KEY=$k" > "$KEY_FILE"; chmod 600 "$KEY_FILE"
    stop_server                                          # a running server still has the old key
fi
KEY=$(cut -d= -f2- "$KEY_FILE")

# 3. Start the server unless it is already answering
if healthy; then
    echo "vLLM is already running on port $PORT. Nothing to do."
    exit 0
fi
stop_server
tmux new-session -d -s vllm "$VENV/bin/vllm serve $MODEL --served-model-name $SERVED \
    --enable-auto-tool-choice --tool-call-parser hermes --max-model-len 32768 --port $PORT \
    --api-key $KEY --enforce-eager 2>&1 | tee ~/vllm.log"
echo "Starting vLLM (the first start downloads the model, about 16 GB) ..."
for _ in $(seq 1 180); do
    if healthy; then
        echo "vLLM is up. Type 'exit' to go back to Sol, then: bash mimic/scripts/run_qwen.sh <run-name>"
        exit 0
    fi
    sleep 5
done
echo "Not up after 15 minutes. See the last lines with: tail -50 ~/vllm.log"
exit 1
