#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/projects/spatial-vlm"

export CUDA_VISIBLE_DEVICES=0
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-2048}"
export SWIFT_PATCH_CONV3D=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODEL="$HOME/models/Qwen3-VL-4B-Instruct"
MODE="${1:-smoke}"

if [ "$MODE" = "smoke" ]; then
    DATA="data/swift/sft_smoke.jsonl"
    OUT="experiments/sft/smoke_b8"
    EXTRA=(
        --max_steps 8
        --eval_strategy no
        --save_steps 8
        --gradient_accumulation_steps 2
    )
elif [ "$MODE" = "full" ]; then
    DATA="data/swift/sft_train.jsonl"
    OUT="experiments/sft/full"
    EXTRA=(
        --num_train_epochs 3
        --val_dataset data/swift/sft_val.jsonl
        --eval_strategy steps
        --eval_steps 250
        --save_steps 250
        --gradient_accumulation_steps 2
    )
else
    echo "Unknown mode: $MODE"
    exit 1
fi

mkdir -p "$OUT"

swift sft \
    --model "$MODEL" \
    --dataset "$DATA" \
    --train_type lora \
    --torch_dtype bfloat16 \
    --attn_impl sdpa \
    --target_modules all-linear \
    --lora_rank 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --freeze_vit true \
    --freeze_aligner true \
    --learning_rate 1e-4 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 2 \
    --gradient_checkpointing true \
    --max_length 8192 \
    --dataset_num_proc 8 \
    --dataloader_num_workers 4 \
    --split_dataset_ratio 0 \
    --logging_steps 1 \
    --save_total_limit 3 \
    --seed 42 \
    --report_to tensorboard \
    --add_version false \
    --create_checkpoint_symlink false \
    --output_dir "$OUT" \
    "${EXTRA[@]}" \
    2>&1 | tee "$OUT/train.log"
