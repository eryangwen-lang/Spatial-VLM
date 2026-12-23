#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/projects/spatial-vlm"

ROOT="experiments/final_eval"

mkdir -p "$ROOT"

MODELS=(
    "Qwen3-VL-4B-Instruct"
    "SpatialVLM-SFT"
    "SpatialVLM-SFT-GRPO-500"
)

NAMES=(
    "base"
    "sft"
    "grpo500"
)

SERVER_PID=""

cleanup() {
    if [[ -n "$SERVER_PID" ]]; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=""
    fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for i in "${!MODELS[@]}"; do

    MODEL="${MODELS[$i]}"
    NAME="${NAMES[$i]}"

    OUT="$ROOT/$NAME"

    mkdir -p "$OUT"

    if ss -H -ltn 'sport = :8000' | grep -q .; then
        echo "Port 8000 is already occupied. Stop the old service first."
        exit 1
    fi

    if [[ -e "$OUT/skyfind_test500/metrics.json" || \
          -e "$OUT/refcocog_test500/metrics.json" ]]; then
        echo "Existing evaluation results: $OUT"
        echo "Inspect them before rerunning."
        exit 1
    fi

    echo "======================================"
    echo "MODEL: $MODEL"
    echo "======================================"

    vllm serve "$HOME/models/$MODEL" \
        --served-model-name spatial-vlm \
        --host 127.0.0.1 \
        --port 8000 \
        --dtype bfloat16 \
        --gpu-memory-utilization 0.35 \
        --max-model-len 4096 \
        --max-num-seqs 32 \
        --enable-prefix-caching \
        --limit-mm-per-prompt '{"image":1,"video":0}' \
        --mm-processor-kwargs '{"size":{"shortest_edge":4096,"longest_edge":2097152}}' \
        --enforce-eager \
        > "$OUT/server.log" 2>&1 &

    SERVER_PID=$!

    echo "Waiting for API server..."

    READY=0

    for attempt in $(seq 1 300); do

        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "Server exited unexpectedly."
            tail -n 50 "$OUT/server.log"
            exit 1
        fi

        if curl --noproxy '*' -fsS \
            --max-time 2 \
            http://127.0.0.1:8000/health \
            > /dev/null 2>&1; then

            READY=1
            break

        fi

        sleep 2
    done

    if [[ "$READY" != 1 ]]; then
        echo "Server startup timed out."
        tail -n 50 "$OUT/server.log"
        exit 1
    fi

    echo "===== SKYFIND TEST ====="

    python -u scripts/eval_grounding_vllm.py \
        --data data/processed/final_eval/skyfind_test500.jsonl \
        --out "$OUT/skyfind_test500" \
        --model spatial-vlm \
        --warmup-data data/processed/skyfind_val_100.jsonl \
        --warmup 5 \
        2>&1 | tee "$OUT/skyfind_eval.log"

    echo "===== REFCOCOG TEST ====="

    python -u scripts/eval_grounding_vllm.py \
        --data data/processed/final_eval/refcocog_test500.jsonl \
        --out "$OUT/refcocog_test500" \
        --model spatial-vlm \
        --warmup-data data/processed/val_100.jsonl \
        --warmup 5 \
        2>&1 | tee "$OUT/refcocog_eval.log"

    echo "Stopping model: $MODEL"

    cleanup

    sleep 5

done

echo "===== ALL FINAL EVALUATIONS COMPLETED ====="
