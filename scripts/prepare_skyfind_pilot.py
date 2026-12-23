import gc
import json
import random
from pathlib import Path

from datasets import load_dataset

rng = random.Random(42)

image_dir = Path.home() / "datasets/skyfind/pilot/validation"
image_dir.mkdir(parents=True, exist_ok=True)

output = Path("data/processed/skyfind_val_100.jsonl")

ds = load_dataset(
    "kunyu241/SkyFind",
    split="validation",
    streaming=True,
)

iterator = iter(ds)
seen = set()
count = 0

try:
    with output.open("w", encoding="utf-8") as f:

        for row in iterator:

            filename = row["fileName"]

            if filename in seen:
                continue

            image = row["image"].convert("RGB")

            W, H = image.size
            candidates = []

            for ann in row["annotations"]:

                x1, y1, x2, y2 = ann["bbox"]

                if not (
                    0 <= x1 < x2 <= W
                    and 0 <= y1 < y2 <= H
                ):
                    continue

                for expression in ann["expressions"]:
                    if expression.strip():
                        candidates.append(
                            (expression.strip(), ann["bbox"])
                        )

            if not candidates:
                continue

            query, box = rng.choice(candidates)

            x1, y1, x2, y2 = box

            bbox_norm = [
                x1 / W * 1000,
                y1 / H * 1000,
                x2 / W * 1000,
                y2 / H * 1000,
            ]

            # 用 PNG 保存解码后的像素，避免 JPEG 二次压缩
            image_path = image_dir / f"{count:04d}.png"
            image.save(image_path)

            prompt = (
                query + "\n"
                'Return only one JSON object in the format '
                '{"bbox": [x1, y1, x2, y2]}. '
                'Use normalized coordinates from 0 to 1000.'
            )

            sample = {
                "sample_id": f"skyfind_val_{count:04d}",
                "source": "skyfind",
                "split": "validation",
                "image_id": filename,
                "image_path": str(image_path),
                "width": W,
                "height": H,
                "query": query,
                "prompt": prompt,
                "bbox_xyxy_px": box,
                "bbox_norm": bbox_norm,
            }

            f.write(json.dumps(sample) + "\n")
            f.flush()

            seen.add(filename)
            count += 1

            print(f"[{count}/100] {filename} {W}x{H}", flush=True)

            if count >= 100:
                break

finally:
    if hasattr(iterator, "close"):
        iterator.close()

    del iterator
    del ds
    gc.collect()

print("Saved samples:", count)
print("Output:", output)

assert count == 100
