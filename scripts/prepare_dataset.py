import json
import random
from pathlib import Path

from datasets import load_dataset

ROOT = Path.home() / "datasets"
ANNO = ROOT / "refcocog/data"

OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
rng = random.Random(SEED)

PROMPT_TEMPLATE = (
    "{query}\n"
    "Return only one JSON object in the format "
    '{{"bbox": [x1, y1, x2, y2]}}. '
    "Use normalized coordinates from 0 to 1000."
)


def load_split(split):

    files = sorted(ANNO.glob(f"{split}-*.parquet"))

    ds = load_dataset(
        "parquet",
        data_files=[str(p) for p in files],
        split="train",
    )

    samples = []

    for row in ds:

        info = json.loads(row["raw_image_info"])

        W, H = info["width"], info["height"]

        x1, y1, x2, y2 = row["bbox"]

        # 像素坐标 -> 0–1000 归一化坐标
        bbox = [
            x1 / W * 1000,
            y1 / H * 1000,
            x2 / W * 1000,
            y2 / H * 1000,
        ]

        image_path = str(ROOT / row["image_path"])

        for i, caption in enumerate(row["captions"]):

            query = caption.strip()

            if not query:
                continue

            samples.append({
                "sample_id":
                    f"refcocog_{row['ref_id']}_{i}",
                "source": "refcocog_umd",
                "split": split,
                "image_id": row["image_id"],
                "image_path": image_path,
                "width": W,
                "height": H,
                "query": query,
                "prompt": PROMPT_TEMPLATE.format(query=query),
                "bbox_xyxy_px": row["bbox"],
                "bbox_norm": bbox,
            })

    return samples


def save_jsonl(name, rows):

    path = OUT / name

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

    print(f"Saved {len(rows):,} samples -> {path}")


print("===== Loading RefCOCOg =====")

train = load_split("train")
val = load_split("validation")
test = load_split("test")

print("Train:", len(train))
print("Validation:", len(val))
print("Test:", len(test))

# 先抽取 GRPO 数据
grpo = rng.sample(train, 1000)

grpo_ids = {
    row["image_id"] for row in grpo
}

# SFT 排除 GRPO 所使用的所有图像
sft_pool = [
    row for row in train
    if row["image_id"] not in grpo_ids
]

sft = rng.sample(sft_pool, 3000)

# 固定评估集
val500 = rng.sample(val, 500)

# 100 条烟测样本，属于固定验证集
val100 = val500[:100]

# 数据隔离检查
sft_ids = {r["image_id"] for r in sft}
val_ids = {r["image_id"] for r in val}
test_ids = {r["image_id"] for r in test}

assert not sft_ids & grpo_ids
assert not sft_ids & val_ids
assert not sft_ids & test_ids
assert not grpo_ids & val_ids
assert not grpo_ids & test_ids
assert not val_ids & test_ids

# 防止后续数据重复或错误覆盖
for rows in [train, val, test, sft, grpo]:
    assert len(rows) == len({
        r["sample_id"] for r in rows
    })

print("Data isolation: PASSED")

# 保存统一数据格式
save_jsonl("train_full.jsonl", train)
save_jsonl("sft_train_3000.jsonl", sft)
save_jsonl("grpo_train_1000.jsonl", grpo)
save_jsonl("val_100.jsonl", val100)
save_jsonl("val_500.jsonl", val500)
save_jsonl("val_full.jsonl", val)
save_jsonl("test_full.jsonl", test)

# 转换为 MS-Swift SFT 格式
swift_rows = []

for row in sft:

    answer = json.dumps({
        "bbox": [
            round(v, 2)
            for v in row["bbox_norm"]
        ]
    })

    swift_rows.append({
        "messages": [
            {
                "role": "user",
                "content": "<image>" + row["prompt"],
            },
            {
                "role": "assistant",
                "content": answer,
            },
        ],
        "images": [row["image_path"]],
    })

save_jsonl("sft_swift_3000.jsonl", swift_rows)

print("\n===== Preparation Complete =====")
