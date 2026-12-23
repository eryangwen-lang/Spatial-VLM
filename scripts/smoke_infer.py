import json
import math
import re
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoProcessor,
)
from qwen_vl_utils import process_vision_info


# 1. 路径配置
MODEL_DIR = Path.home() / "models/Qwen3-VL-8B-Instruct"
OUT_DIR = Path("experiments/baseline/smoke")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. 创建测试图片
W, H = 800, 480

image = Image.new("RGB", (W, H), (245, 243, 237))
draw = ImageDraw.Draw(image)

draw.ellipse(
    (112, 160, 272, 320),
    fill=(57, 120, 206),
)

draw.rectangle(
    (512, 160, 672, 320),
    fill=(217, 64, 64),
)

image_path = (OUT_DIR / "input.png").resolve()
image.save(image_path)

gt_bbox = [640, 1000 / 3, 840, 2000 / 3]


# 3. 加载模型
print("===== Loading Model =====")

torch.cuda.reset_peak_memory_stats()

torch.cuda.synchronize()
start = time.perf_counter()

model = Qwen3VLForConditionalGeneration.from_pretrained(
    str(MODEL_DIR),
    dtype=torch.bfloat16,
    device_map={"": 0},
    attn_implementation="sdpa",
    local_files_only=True,
)

model.eval()

processor = AutoProcessor.from_pretrained(
    str(MODEL_DIR),
    local_files_only=True,
)

torch.cuda.synchronize()
load_time = time.perf_counter() - start

print("Model:", type(model).__name__)
print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
print("Model dtype:", model.dtype)
print("Model device:", model.device)
print("Load time:", round(load_time, 3), "s")
print(
    "Model VRAM:",
    round(torch.cuda.memory_allocated() / 2**30, 3),
    "GiB",
)


# 4. 构建多模态输入
prompt = (
    "Find the red rectangle to the right of the blue circle. "
    "Return only one JSON object in the format "
    '{"bbox": [x1, y1, x2, y2]}. '
    "Use normalized coordinates from 0 to 1000."
)

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": str(image_path),
            },
            {
                "type": "text",
                "text": prompt,
            },
        ],
    }
]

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


# 5. 查看模型输入
print("\n===== Input Information =====")

for key, value in inputs.items():
    if hasattr(value, "shape"):
        print(key, value.shape, value.dtype)

input_tokens = inputs.input_ids.shape[1]

visual_tokens = int(
    (inputs.input_ids == model.config.image_token_id)
    .sum()
    .item()
)

print("Total input tokens:", input_tokens)
print("Visual tokens:", visual_tokens)


# 6. 执行推理
print("\n===== Generating =====")

torch.cuda.synchronize()
start = time.perf_counter()

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
    )

torch.cuda.synchronize()
latency = time.perf_counter() - start

generated = output[:, input_tokens:]

answer = processor.batch_decode(
    generated,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False,
)[0]

print("\n===== Model Output =====")
print(answer)

print("\n===== Performance =====")
print("Generation latency:", round(latency * 1000, 2), "ms")
print("Output tokens:", generated.shape[1])
print(
    "Peak allocated VRAM:",
    round(torch.cuda.max_memory_allocated() / 2**30, 3),
    "GiB",
)


# 7. 解析模型输出
# 允许纯 JSON 或单层 JSON Markdown 代码围栏
raw = answer.strip()

match = re.fullmatch(
    r"```(?:json)?\s*(.*?)\s*```",
    raw,
    flags=re.S,
)

if match:
    raw = match.group(1)

bbox = None

try:
    obj = json.loads(raw)
    candidate = obj["bbox"]

    if (
        isinstance(obj, dict)
        and set(obj) == {"bbox"}
        and isinstance(candidate, list)
        and len(candidate) == 4
        and all(
            type(v) in (int, float)
            and math.isfinite(v)
            for v in candidate
        )
    ):
        x1, y1, x2, y2 = candidate

        if 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000:
            bbox = candidate

except (ValueError, KeyError, TypeError):
    pass


# 8. 计算 IoU
def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])

    return inter / (area_a + area_b - inter)


score = iou(bbox, gt_bbox) if bbox is not None else 0.0

print("\n===== Grounding Evaluation =====")
print("Valid JSON and bbox:", bbox is not None)
print("Ground truth:", gt_bbox)
print("Prediction:", bbox)
print("IoU:", round(score, 4))


# 9. 可视化
result = image.copy()
draw = ImageDraw.Draw(result)


def to_pixel(box):
    return [
        round(box[0] * W / 1000),
        round(box[1] * H / 1000),
        round(box[2] * W / 1000),
        round(box[3] * H / 1000),
    ]


draw.rectangle(
    to_pixel(gt_bbox),
    outline="green",
    width=4,
)

if bbox is not None:
    draw.rectangle(
        to_pixel(bbox),
        outline="blue",
        width=3,
    )

result.save(OUT_DIR / "prediction.png")


# 10. 保存实验结果
metrics = {
    "model": str(MODEL_DIR),
    "parameters": sum(p.numel() for p in model.parameters()),
    "prompt": prompt,
    "raw_output": answer,
    "valid_bbox": bbox is not None,
    "ground_truth": gt_bbox,
    "prediction": bbox,
    "iou": score,
    "input_tokens": input_tokens,
    "visual_tokens": visual_tokens,
    "output_tokens": generated.shape[1],
    "generation_latency_ms": latency * 1000,
    "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
}

(OUT_DIR / "metrics.json").write_text(
    json.dumps(metrics, indent=2),
    encoding="utf-8",
)

print("\nResults saved to:", OUT_DIR)
