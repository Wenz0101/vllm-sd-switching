#!/usr/bin/env bash
set -euo pipefail

MODEL="/NVME1/wenv/Qwen3-4B-Instruct-2507"
SPEC_MODEL="/NVME1/wenv/Qwen3-4B-DFlash-b16"
SERVED_MODEL_NAME="Qwen3-4B"
GPU="0"
PORT=8001
TP=1
NUM_SPEC_TOKENS=15
MAX_MODEL_LEN=20480
GPU_MEMORY_UTILIZATION=0.75
LOG_FILE="/home/wenv/vllm-v0.26.0/logs/serve_vllm.log"
CACHE_ROOT="${CACHE_ROOT:-/home/wenv/.cache/vllm-dflash-engine}"
CONDA_ENV="vllm-v0.26.0"

ENABLE_DYNAMIC_SD="${ENABLE_DYNAMIC_SD:-1}"
DRAFTER_NUM_LAYERS="${DRAFTER_NUM_LAYERS:-4}"
LOG_DRAFT_VERIFY_TIME="${LOG_DRAFT_VERIFY_TIME:-false}"

if ! [[ "$DRAFTER_NUM_LAYERS" =~ ^[1-9][0-9]*$ ]]; then
    echo "DRAFTER_NUM_LAYERS must be a positive integer" >&2
    exit 1
fi
if [[ "$LOG_DRAFT_VERIFY_TIME" != "true" && "$LOG_DRAFT_VERIFY_TIME" != "false" ]]; then
    echo "LOG_DRAFT_VERIFY_TIME must be true or false" >&2
    exit 1
fi


source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export CUDA_VISIBLE_DEVICES="$GPU"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export VLLM_CACHE_ROOT="$CACHE_ROOT"

export VLLM_USE_V2_MODEL_RUNNER=0

mkdir -p "$(dirname "$LOG_FILE")" "$CACHE_ROOT"

# Use one config (the original script overwrote SPECULATIVE_CONFIG).
if [[ "$ENABLE_DYNAMIC_SD" == "1" ]]; then
    SPECULATIVE_CONFIG=$(cat <<JSON
{
  "method": "dflash",
  "model": "$SPEC_MODEL",
  "drafter_num_layers": $DRAFTER_NUM_LAYERS,
  "log_draft_verify_time": $LOG_DRAFT_VERIFY_TIME,
  "num_speculative_tokens": $NUM_SPEC_TOKENS,
  "num_speculative_tokens_per_batch_size": [
    [1, 8, 15],
    [9, 16, 15],
    [17, 256, 15]
  ]
}
JSON
)
else
    SPECULATIVE_CONFIG=$(cat <<JSON
{
  "method": "dflash",
  "model": "$SPEC_MODEL",
  "drafter_num_layers": $DRAFTER_NUM_LAYERS,
  "log_draft_verify_time": $LOG_DRAFT_VERIFY_TIME,
  "num_speculative_tokens": $NUM_SPEC_TOKENS
}
JSON
)
fi

printf '%s\n' "==================================================" \
    "Launching vLLM v0.26.0 with DFlash" \
    "Target:       $MODEL" \
    "DFlash draft: $SPEC_MODEL" \
    "Served model: $SERVED_MODEL_NAME" \
    "Spec tokens:  $NUM_SPEC_TOKENS" \
    "Dynamic SD:   $ENABLE_DYNAMIC_SD" \
    "Draft layers: $DRAFTER_NUM_LAYERS" \
    "Timing logs:  $LOG_DRAFT_VERIFY_TIME" \
    "GPU / TP:     $GPU / $TP" \
    "Port:         $PORT" \
    "Max len:      $MAX_MODEL_LEN" \
    "Log file:     $LOG_FILE" \
    "=================================================="

nohup vllm serve "$MODEL" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --max-model-len "$MAX_MODEL_LEN" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --dtype bfloat16 \
    --attention-backend FLASH_ATTN \
    --speculative-config "$SPECULATIVE_CONFIG" \
    --max-num-batched-tokens 8192 \
    > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!

echo "vLLM launch process PID: $PID (service readiness is not guaranteed yet)"
echo "View logs: tail -f '$LOG_FILE'"
echo "Verify:    python test_dflash.py --server http://127.0.0.1:$PORT --wait 300"
echo "Stop:      kill $PID"
