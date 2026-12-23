import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch

from PIL import Image
from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoProcessor,
)
from qwen_vl_utils import process_vision_info


def parse_bbox(answer):

    answer = answer.strip()

    match = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        answer,
        flags=re.S,
    )

    if match:
        answer = match.group(1)

    try:
        obj = json.loads(answer)

        if not isinstance(obj, dict):
            return None

        if set(obj) != {"bbox"}:
            return None

        box = obj["bbox"]

        if not isinstance(box, list) or len(box) != 4:
            return None

        if not all(
            type(v) in (float, int) and math.isfinite(v)
            for v in box
        ):
            return None

        x1, y1, x2, y2 = box

        if not (
            0 <= x1 < x2 <= 1000
            and 0 <= y1 < y2 <= 1000
        ):
            return None

        return box

    except (ValueError, TypeError, KeyError):
        return None


def iou(a, b):

    if a is None:
        return 0.0

    inter = (
        max(0, min(a[2], b[2]) - max(a[0], b[0]))
        * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    )

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])

    return inter / (area_a + area_b - inter)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--data",
    default="data/processed/val_100.jsonl",
)

parser.add_argument(
    "--out",
    default="experiments/baseline/val100",
)

parser.add_argument(
    "--model",
    default=str(Path.home() / "models/Qwen3-VL-8B-Instruct"),
)

args = parser.parse_args()

model_dir = Path(args.model).expanduser()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

rows = [
    json.loads(line)
    for line in Path(args.data).read_text().splitlines()
]

print("Loading model...")

model = Qwen3VLForConditionalGeneration.from_pretrained(
    str(model_dir),
    dtype=torch.bfloat16,
    device_map={"": 0},
    attn_implementation="sdpa",
    local_files_only=True,
).eval()

processor = AutoProcessor.from_pretrained(
    str(model_dir),
    local_files_only=True,
)

MAX_PIXELS = int(__import__("os").environ.get("SPATIAL_MAX_PIXELS", "524288"))


def predict(row):

    image = Image.open(row["image_path"]).convert("RGB")

    assert image.size == (row["width"], row["height"])

    messages = [{
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": image,
                "max_pixels": MAX_PIXELS,
            },
            {
                "type": "text",
                "text": row["prompt"],
            },
        ],
    }]

    torch.cuda.synchronize()
    start = time.perf_counter()

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    images, videos = process_vision_info(
        messages,
        image_patch_size=16,
    )

    inputs = processor(
        text=[text],
        images=images,
        videos=videos,
        do_resize=False,
        return_tensors="pt",
    ).to(model.device)

    input_len = inputs.input_ids.shape[1]

    visual_tokens = int(
        (inputs.input_ids == model.config.image_token_id)
        .sum()
        .item()
    )

    with torch.inference_mode():

        generated = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
        )[:, input_len:]

    answer = processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    torch.cuda.synchronize()

    latency_ms = (time.perf_counter() - start) * 1000

    bbox = parse_bbox(answer)

    return {
        "sample_id": row["sample_id"],
        "image_path": row["image_path"],
        "query": row["query"],
        "ground_truth": row["bbox_norm"],
        "prediction": bbox,
        "raw_output": answer,
        "valid": bbox is not None,
        "iou": iou(bbox, row["bbox_norm"]),
        "latency_ms": latency_ms,
        "visual_tokens": visual_tokens,
        "input_tokens": input_len,
        "output_tokens": generated.shape[1],
    }


print("Warming up...")

predict(rows[0])
torch.cuda.reset_peak_memory_stats()

print(f"Evaluating {len(rows)} samples...")

results = []

with (out / "predictions.jsonl").open("w") as f:

    for i, row in enumerate(rows, 1):

        result = predict(row)
        results.append(result)

        f.write(
            json.dumps(result, ensure_ascii=False) + "\n"
        )
        f.flush()

        scores = [r["iou"] for r in results]

        print(
            f"[{i}/{len(rows)}] "
            f"IoU={result['iou']:.4f} "
            f"Mean IoU={np.mean(scores):.4f} "
            f"Latency={result['latency_ms']:.1f}ms",
            flush=True,
        )

scores = np.array([r["iou"] for r in results])
latencies = np.array([r["latency_ms"] for r in results])

metrics = {
    "model": str(model_dir),
    "dataset": args.data,
    "num_samples": len(results),
    "acc_at_0.5": float(np.mean(scores >= 0.5)),
    "acc_at_0.75": float(np.mean(scores >= 0.75)),
    "mean_iou": float(scores.mean()),
    "valid_json_rate": float(
        np.mean([r["valid"] for r in results])
    ),
    "mean_latency_ms": float(latencies.mean()),
    "p50_latency_ms": float(np.percentile(latencies, 50)),
    "p95_latency_ms": float(np.percentile(latencies, 95)),
    "mean_visual_tokens": float(
        np.mean([r["visual_tokens"] for r in results])
    ),
    "peak_vram_gib":
        torch.cuda.max_memory_allocated() / 2**30,
    "max_pixels": MAX_PIXELS,
    "max_new_tokens": 128,
}

(out / "metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

print("\n===== FINAL METRICS =====")
print(json.dumps(metrics, indent=2))
