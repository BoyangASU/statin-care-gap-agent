#!/usr/bin/env bash
#SBATCH --job-name=mimic_full_agent
#SBATCH --partition=htc,public
#SBATCH --gres=gpu:a100:1
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --output=%x_%j.log
# Run the record-review agent on the full MIMIC-IV with local Qwen3-8B in its own GPU job:
# start one vLLM server per GPU of this job (127.0.0.1 only), run mimic.run_agent spread over
# them, evaluate, stop the servers. The job log holds progress counts and aggregate tables only.
#
# Submit from the repository root:
#   sbatch mimic/scripts/full_agent.sbatch                                  # smoke test: 50 patients, k=1
#   RUN=qwen_k5_n1000 ARGS="--n 1000 --k 5" sbatch --gres=gpu:a100:4 --time=12:00:00 \
#        --partition=public mimic/scripts/full_agent.sbatch
# Options: RUN (run name), ARGS (extra run_agent options), WORKERS (parallel patients per server,
# default 16), BOOTSTRAP (bootstrap resamples for evaluate, default 0).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/statin-mimic}" || exit 1
# shellcheck disable=SC1091
source "/scratch/$USER/venvs/statin/bin/activate"
module load cuda-13.0.1-gcc-13.2.0 2>/dev/null || true
export MIMIC_DATASET=full OPENAI_API_KEY=EMPTY HF_HOME=/scratch/$USER/hf
umask 077

RUN=${RUN:-qwen_smoke_n50_k1}
ARGS=${ARGS:-"--n 50 --k 1"}
WORKERS=${WORKERS:-16}
BOOTSTRAP=${BOOTSTRAP:-0}
LOGS=/scratch/$USER/mimic/vllm_logs
mkdir -p "$LOGS"
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
NGPU=${#GPUS[@]}
echo "host $(hostname), GPUs ${CUDA_VISIBLE_DEVICES:-?}, run $RUN, args: $ARGS, $(date '+%F %T')"

PIDS=() URLS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; }
trap cleanup EXIT
for i in $(seq 0 $((NGPU - 1))); do
    port=$((8001 + i))
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} vllm serve Qwen/Qwen3-8B --served-model-name qwen3-8b \
        --host 127.0.0.1 --port "$port" --enable-auto-tool-choice --tool-call-parser hermes \
        --max-model-len 32768 --gpu-memory-utilization 0.90 > "$LOGS/${SLURM_JOB_ID:-x}_$i.log" 2>&1 &
    PIDS+=($!) URLS+=("http://127.0.0.1:$port/v1")
done
for i in $(seq 0 $((NGPU - 1))); do
    port=$((8001 + i)) ok=0
    for _ in $(seq 1 480); do        # up to 40 min: importing vLLM on a cold node alone can take ~10 min
        if [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "127.0.0.1:$port/health")" = 200 ]; then ok=1; break; fi
        kill -0 "${PIDS[$i]}" 2>/dev/null || break
        sleep 5
    done
    if [ $ok = 1 ]; then echo "vLLM $i up on port $port ($(date +%T))"
    else echo "vLLM $i did not start; errors:"; grep -E "Error|error" "$LOGS/${SLURM_JOB_ID:-x}_$i.log" | tail -5; exit 1; fi
done

BASE=$(IFS=','; echo "${URLS[*]}")
t0=$(date +%s)
# shellcheck disable=SC2086
python -m mimic.run_agent --backend openai --base-url "$BASE" --model qwen3-8b \
    --workers $((WORKERS * NGPU)) --run-name "$RUN" $ARGS
echo "agent run took $(( ($(date +%s) - t0) / 60 )) min"
python -m mimic.evaluate --run "$RUN" --bootstrap "$BOOTSTRAP"
echo "=== done ($(date '+%F %T'))"
