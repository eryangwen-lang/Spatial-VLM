#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/projects/spatial-vlm"

export CUDA_VISIBLE_DEVICES=0
export NPROC_PER_NODE=1
export IMAGE_MAX_TOKEN_NUM=2048
export SWIFT_PATCH_CONV3D=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_ENDPOINT=https://hf-mirror.com

MODEL="$HOME/models/SpatialVLM-SFT"
MODE="${1:-smoke}"

case "$MODE" in
    smoke)
        DATA="data/swift/grpo_smoke.jsonl"
        OUT="experiments/grpo/smoke"
        EXTRA=(--max_steps 3 --save_steps 3)
        ;;
    pilot)
        DATA="data/swift/grpo_train.jsonl"
        OUT="experiments/grpo/pilot"
        EXTRA=(--max_steps 100 --save_steps 50)
        ;;
    full)
        DATA="data/swift/grpo_train.jsonl"
        OUT="experiments/grpo/full"
        EXTRA=(--num_train_epochs 1 --save_steps 500)
        ;;
    *)
        echo "Usage: $0 {smoke|pilot|full}"
        exit 1
        ;;
esac

test -d "$MODEL"
test -f "$DATA"
test -f plugins/grounding_reward.py

mkdir -p "$OUT"

swift rlhf \
    --rlhf_type grpo \
    --model "$MODEL" \
    --dataset "$DATA" \
    --external_plugins plugins/grounding_reward.py \
    --reward_funcs grounding_reward \
    --train_type lora \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --target_modules all-linear \
    --lora_rank 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --freeze_vit true \
    --freeze_aligner true \
    --learning_rate 5e-6 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --beta 0.04 \
    --num_generations 4 \
    --num_iterations 1 \
    --temperature 0.8 \
    --max_completion_length 128 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --steps_per_generation 4 \
    --gradient_checkpointing true \
    --max_length 8192 \
    --use_vllm false \
    --remove_unused_columns false \
    --dataset_num_proc 8 \
    --dataloader_num_workers 4 \
    --split_dataset_ratio 0 \
    --eval_strategy no \
    --save_strategy steps \
    --logging_steps 1 \
    --save_total_limit 3 \
    --log_completions true \
    --report_to tensorboard \
    --seed 42 \
    --add_version false \
    --create_checkpoint_symlink false \
    --output_dir "$OUT" \
    "${EXTRA[@]}" \
    2>&1 | tee "$OUT/train.log"
