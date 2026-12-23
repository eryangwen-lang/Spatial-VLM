import json
from pathlib import Path

def convert(src, dst, mode="sft", limit=None):

    count = 0

    with open(src) as f, open(dst, "w") as out:
        for line in f:

            row = json.loads(line)
            assert Path(row["image_path"]).is_file()

            sample = {
                "messages": [
                    {
                        "role": "user",
                        "content": "<image>" + row["prompt"]
                    }
                ],
                "images": [row["image_path"]]
            }

            if mode == "sft":
                bbox = [
                    max(0, min(1000, round(v)))
                    for v in row["bbox_norm"]
                ]

                for a, b in [(0, 2), (1, 3)]:
                    if bbox[a] >= bbox[b]:
                        bbox[b] = min(1000, bbox[a] + 1)
                        bbox[a] = min(bbox[a], bbox[b] - 1)

                sample["messages"].append({
                    "role": "assistant",
                    "content": json.dumps({"bbox": bbox})
                })

            elif mode == "grpo":
                sample["solution"] = json.dumps({
                    "bbox": row["bbox_norm"]
                })

            out.write(json.dumps(
                sample, ensure_ascii=False
            ) + "\n")

            count += 1

            if limit and count >= limit:
                break

    print(dst, "Samples:", count)


convert(
    "data/processed/skyfind_sft_train.jsonl",
    "data/swift/sft_train.jsonl"
)

convert(
    "data/processed/skyfind_val_500.jsonl",
    "data/swift/sft_val.jsonl"
)

convert(
    "data/processed/skyfind_sft_train.jsonl",
    "data/swift/sft_smoke.jsonl",
    limit=64
)

convert(
    "data/processed/skyfind_grpo_train.jsonl",
    "data/swift/grpo_train.jsonl",
    mode="grpo"
)

convert(
    "data/processed/skyfind_grpo_train.jsonl",
    "data/swift/grpo_smoke.jsonl",
    mode="grpo",
    limit=32
)
