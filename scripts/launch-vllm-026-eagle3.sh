#!/bin/bash

MODEL="/NVME1/wenv/Qwen3-4B-Instruct-2507"
SPEC_MODEL="/NVME1/wenv/Qwen3-4B-Instruct-2507-Eagle3"
SERVED_MODEL_NAME="Qwen3-4B"
GPU="0"
PORT=8001
TP=1
NUM_SPEC_TOKENS=3
MAX_MODEL_LEN=20480
GPU_MEMORY_UTILIZATION=0.85
LOG_FILE="/home/wenv/vllm-v0.26.0/logs/serve_vllm.log"
CACHE_ROOT="${CACHE_ROOT:-/home/wenv/.cache/vllm-asd-engine}"

VENV_ACTIVATE="conda activate vllm-v0.26.0"

echo "=================================================="
echo "🚀 Launching vLLM with Speculative Decoding"
echo "--------------------------------------------------"
echo " 📦 Target Model:      $MODEL"
echo " 🦅 Speculative Model: $SPEC_MODEL"
echo " 🔄 Spec Tokens:       $NUM_SPEC_TOKENS"
echo " 🔌 Port:              $PORT"
echo " 🎮 GPU:               $GPU"
echo " 🧩 TP Size:           $TP"
echo " 📏 Max Model Len:     $MAX_MODEL_LEN"
echo " 📝 Log File:          $LOG_FILE"
echo " 🗃️ Cache Root:        $CACHE_ROOT"
echo "=================================================="

source ~/miniconda3/etc/profile.d/conda.sh
$VENV_ACTIVATE
export CUDA_VISIBLE_DEVICES=$GPU
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export VLLM_CACHE_ROOT="$CACHE_ROOT"

# SPECULATIVE_CONFIG=$(cat <<EOF
# {
#   "method": "eagle3",
#   "model": "$SPEC_MODEL",
#   "num_speculative_tokens": $NUM_SPEC_TOKENS
# }
# EOF
# )

SPECULATIVE_CONFIG=$(cat <<EOF
{
  "method": "eagle3",
  "model": "$SPEC_MODEL",
  "num_speculative_tokens": $NUM_SPEC_TOKENS,
  "num_speculative_tokens_per_batch_size": [
    [1, 4, 3],
    [5, 8, 2],
    [9, 15, 1],
    [16, 256, 0]
  ]
}
EOF
)


nohup vllm serve "$MODEL" \
    --host 0.0.0.0 \
    --port $PORT \
    --tensor-parallel-size $TP \
    --max-model-len $MAX_MODEL_LEN \
    --served-model-name $SERVED_MODEL_NAME \
    --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \
    --speculative-config "$SPECULATIVE_CONFIG" \
    > "$LOG_FILE" 2>&1 &
PID=$!

echo ""
echo "✅ Model launched in background with PID: $PID"
echo "💡 View logs:      tail -f $LOG_FILE"
echo "💡 Kill process:   kill $PID"
