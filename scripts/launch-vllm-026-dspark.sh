#!/usr/bin/env bash
# SPEC_MODEL=/path/to/dspark PORT=8002 \
#   bash scripts/launch-vllm-026-dspark.sh
# DRY_RUN=1 prints the command without activating the environment or launching.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

# Supply a DSpark checkpoint trained for MODEL.
MODEL="${MODEL:-/NVME1/wenv/Qwen3-4B-Instruct-2507}"
SPEC_MODEL="${SPEC_MODEL:-/NVME1/wenv/dspark_qwen3_4b_block7}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B}"
GPU="${GPU:-0}"
PORT="${PORT:-8001}"
TP="${TP:-1}"
# Match this to the DSpark checkpoint's block size.
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-7}"
LOG_DRAFT_VERIFY_TIME="${LOG_DRAFT_VERIFY_TIME:-false}"
# DSpark uses a fixed draft length matching its checkpoint block size.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-20480}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
CONDA_ENV="${CONDA_ENV:-vllm-v0.26.0}"
CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
# DSpark is implemented only by the V2 runner.
VLLM_USE_V2_MODEL_RUNNER=1
DRY_RUN="${DRY_RUN:-0}"

if [[ -z "$SPEC_MODEL" ]]; then
    echo "Set SPEC_MODEL to a DSpark checkpoint path or model ID matching MODEL=$MODEL" >&2
    exit 1
fi

for name in PORT TP NUM_SPEC_TOKENS MAX_MODEL_LEN \
    MAX_NUM_BATCHED_TOKENS MAX_NUM_SEQS; do
    if ! [[ "${!name}" =~ ^[1-9][0-9]*$ ]]; then
        echo "$name must be a positive integer" >&2
        exit 1
    fi
done
if [[ "$LOG_DRAFT_VERIFY_TIME" != "true" && "$LOG_DRAFT_VERIFY_TIME" != "false" ]]; then
    echo "LOG_DRAFT_VERIFY_TIME must be true or false" >&2
    exit 1
fi
if [[ "$DRY_RUN" != "0" && "$DRY_RUN" != "1" ]]; then
    echo "DRY_RUN must be 0 or 1" >&2
    exit 1
fi

LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/logs/serve_dspark.log}"
if [[ "$LOG_FILE" != /* ]]; then
    LOG_FILE="$PWD/$LOG_FILE"
fi
CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache/vllm-dspark-engine}"

SPECULATIVE_CONFIG=$(cat <<JSON
{
  "method": "dspark",
  "model": "$SPEC_MODEL",
  "num_speculative_tokens": $NUM_SPEC_TOKENS,
  "log_draft_verify_time": $LOG_DRAFT_VERIFY_TIME
}
JSON
)

COMMAND=(
    vllm serve "$MODEL"
    --host 0.0.0.0
    --port "$PORT"
    --tensor-parallel-size "$TP"
    --max-model-len "$MAX_MODEL_LEN"
    --served-model-name "$SERVED_MODEL_NAME"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --dtype bfloat16
    --attention-backend FLASH_ATTN
    --speculative-config "$SPECULATIVE_CONFIG"
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
    --max-num-seqs "$MAX_NUM_SEQS"
    "$@"
)

printf '%s\n' \
    "Launching vLLM v0.26.0 with DSpark" \
    "Target: $MODEL" \
    "Drafter: $SPEC_MODEL" \
    "Draft tokens: $NUM_SPEC_TOKENS" \
    "Timing logs: $LOG_DRAFT_VERIFY_TIME" \
    "GPU: $GPU | TP: $TP | port: $PORT | V2 runner: $VLLM_USE_V2_MODEL_RUNNER" \
    "Log file: $LOG_FILE" \
    "Speculative config: $SPECULATIVE_CONFIG"

if [[ "$DRY_RUN" == "1" ]]; then
    printf 'Command: '
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd -- "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_CACHE_ROOT="$CACHE_ROOT"
export VLLM_USE_V2_MODEL_RUNNER
export VLLM_BATCH_INVARIANT=1

mkdir -p -- "$(dirname -- "$LOG_FILE")" "$CACHE_ROOT"

nohup "${COMMAND[@]}" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
echo "Launch process PID: $PID (service readiness is not guaranteed yet)"
printf 'View logs: tail -f %q\n' "$LOG_FILE"
printf 'Stop: kill %s\n' "$PID"
printf 'Benchmark: '
printf '%q ' "$PROJECT_ROOT/.venv/bin/python" "$SCRIPT_DIR/test.py" \
    --server "http://127.0.0.1:$PORT" --model "$SERVED_MODEL_NAME" \
    --wait 300 --requests 32 --batch-size 8
printf '\n'
