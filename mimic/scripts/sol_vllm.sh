#!/usr/bin/env bash
# Run ON the Sol GPU node (e.g. sg046), not on the login node. Starts one Qwen3-8B vLLM server per GPU,
# each in its own tmux session (vllm0, vllm1, ...), listening only on this node (127.0.0.1), ports 8001, 8002, ...
# Nothing leaves the node, so no API key and no --allow-remote are needed.
#
#   bash mimic/scripts/sol_vllm.sh start     start the servers (skips the ones already up) and wait until they answer
#   bash mimic/scripts/sol_vllm.sh status    which servers answer, and GPU memory in use
#   bash mimic/scripts/sol_vllm.sh stop      stop all servers (frees the GPUs)
#
# Options (environment variables):
#   NGPU=3        how many servers (default: every GPU this job can see)
#   EAGER=0       allow CUDA graphs (faster decoding). Default 1 (--enforce-eager), because CUDA-graph capture
#                 hung on Thunder; if EAGER=0 works on Sol it is a free speed-up.
#   HF_HOME=...   where the model is downloaded (default /scratch/$USER/hf, about 16 GB, first start only)
# Logs: /scratch/$USER/vllm_logs/vllm<i>.log
set -uo pipefail
CMD=${1:-start}
MODEL=${MODEL:-Qwen/Qwen3-8B}
SERVED=${SERVED:-qwen3-8b}
BASE_PORT=${BASE_PORT:-8001}
EAGER=${EAGER:-1}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
LOGS=/scratch/$USER/vllm_logs
VENV=/scratch/$USER/venvs/statin
mkdir -p "$HF_HOME" "$LOGS"

# The GPUs this Slurm job owns, e.g. "0,1,2". Each server gets one of them.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
    mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' ')
fi
NGPU=${NGPU:-${#GPUS[@]}}
if [ "$NGPU" -lt 1 ]; then
    echo "No GPU visible. Run this on the GPU node (prompt like boyangxu@sg046), not on the login node."
    exit 1
fi

healthy() { [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "127.0.0.1:$1/health")" = "200" ]; }

start_one() {   # start_one I : server I on GPU ${GPUS[I]}, port BASE_PORT+I
    local i=$1 port=$((BASE_PORT + $1)) gpu=${GPUS[$1]}
    if healthy "$port"; then echo "vllm$i (GPU $gpu, port $port) is already up."; return; fi
    tmux kill-session -t "vllm$i" 2>/dev/null || true
    local eager=""; [ "$EAGER" = "1" ] && eager="--enforce-eager"
    # A small launcher in a login shell, so that "module" is defined as in your own terminal.
    local launcher=$LOGS/run_vllm$i.sh
    {
        echo "module load cuda-13.0.1-gcc-13.2.0 2>/dev/null || true"
        echo "source $VENV/bin/activate"
        echo "export HF_HOME=$HF_HOME CUDA_VISIBLE_DEVICES=$gpu"
        echo "vllm serve $MODEL --served-model-name $SERVED --host 127.0.0.1 --port $port \\"
        echo "    --enable-auto-tool-choice --tool-call-parser hermes --max-model-len 32768 \\"
        echo "    --gpu-memory-utilization 0.90 $eager 2>&1 | tee $LOGS/vllm$i.log"
    } > "$launcher"
    tmux new-session -d -s "vllm$i" "bash -l $launcher"
    echo "Starting vllm$i on GPU $gpu, port $port (log: $LOGS/vllm$i.log) ..."
}

wait_one() {    # wait_one I : wait up to 20 minutes for server I
    local port=$((BASE_PORT + $1))
    for _ in $(seq 1 240); do
        if healthy "$port"; then echo "vllm$1 is up on port $port."; return 0; fi
        if ! tmux has-session -t "vllm$1" 2>/dev/null; then
            echo "vllm$1 exited. Last lines of its log:"; tail -20 "$LOGS/vllm$1.log"; return 1
        fi
        sleep 5
    done
    echo "vllm$1 not up after 20 minutes. See: tail -50 $LOGS/vllm$1.log"; return 1
}

case "$CMD" in
start)
    if [ ! -x "$VENV/bin/vllm" ]; then
        echo "vLLM is not installed in $VENV. Install it once with:"
        echo "  source $VENV/bin/activate && pip install vllm"
        exit 1
    fi
    # Server 0 first: on the first start it downloads the model, and the others then reuse the download.
    start_one 0; wait_one 0 || exit 1
    for i in $(seq 1 $((NGPU - 1))); do start_one "$i"; done
    ok=1
    for i in $(seq 1 $((NGPU - 1))); do wait_one "$i" || ok=0; done
    [ $ok = 1 ] && echo "All $NGPU servers are up: ports $BASE_PORT-$((BASE_PORT + NGPU - 1))."
    ;;
status)
    for i in $(seq 0 $((NGPU - 1))); do
        port=$((BASE_PORT + i))
        if healthy "$port"; then echo "vllm$i port $port: up"; else echo "vllm$i port $port: DOWN"; fi
    done
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
    ;;
stop)
    for i in $(seq 0 $((NGPU - 1))); do tmux kill-session -t "vllm$i" 2>/dev/null && echo "stopped vllm$i"; done
    sleep 5; pkill -u "$USER" -f "vllm serve" 2>/dev/null || true
    ;;
*)
    echo "usage: bash mimic/scripts/sol_vllm.sh start|status|stop"; exit 1 ;;
esac
