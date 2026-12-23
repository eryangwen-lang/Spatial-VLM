import json
import math
from pathlib import Path
from itertools import combinations

from datasets import load_dataset

ROOT = Path.home() / "datasets"
ANNO = ROOT / "refcocog/data"

report = {}
split_ids = {}

for split in ["train", "validation", "test"]:

    files = sorted(ANNO.glob(f"{split}-*.parquet"))

    assert files, f"Missing annotations: {split}"

    ds = load_dataset(
        "parquet",
        data_files=[str(p) for p in files],
        split="train",
    )

    ids = set()
    missing = set()
    bad_bbox = 0
    bbox_mismatch = 0
    expressions = 0

    for row in ds:
        ids.add(row["image_id"])

        expressions += len(row["captions"])

        image_path = ROOT / row["image_path"]

        if not image_path.is_file():
            missing.add(str(image_path))

        info = json.loads(row["raw_image_info"])
        ann = json.loads(row["raw_anns"])

        W, H = info["width"], info["height"]

        x1, y1, x2, y2 = row["bbox"]

        if not (
            0 <= x1 < x2 <= W
            and 0 <= y1 < y2 <= H
        ):
            bad_bbox += 1

        # 原始 COCO bbox 格式：xywh
        x, y, w, h = ann["bbox"]

        expected = [x, y, x + w, y + h]

        if not all(
            math.isclose(a, b, abs_tol=1e-4)
            for a, b in zip(row["bbox"], expected)
        ):
            bbox_mismatch += 1

    split_ids[split] = ids

    report[split] = {
        "annotations": len(ds),
        "unique_images": len(ids),
        "expressions": expressions,
        "missing_images": len(missing),
        "invalid_bbox": bad_bbox,
        "bbox_mismatch": bbox_mismatch,
    }

    print(f"\n===== {split.upper()} =====")

    for key, value in report[split].items():
        print(f"{key}: {value}")

print("\n===== DATA LEAKAGE CHECK =====")

report["overlap"] = {}

for a, b in combinations(split_ids, 2):

    overlap = len(split_ids[a] & split_ids[b])

    report["overlap"][f"{a}_{b}"] = overlap

    print(f"{a} / {b}: {overlap}")

output = Path("reports/dataset_audit.json")

output.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\nAudit report saved:", output)
