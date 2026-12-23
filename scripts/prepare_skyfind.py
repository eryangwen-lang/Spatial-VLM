import random
import json
import math
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from io import BytesIO

import pyarrow.parquet as pq
from PIL import Image

rng = random.Random(42)

root = Path.home() / "datasets/skyfind_subset"
image_root = root / "images"
output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

groups = {}
blocked_names = set()
blocked_hashes = set()
report = {}

# 优先保留测试集和验证集
for split in ["test", "validation", "train"]:

    current = []
    stats = Counter()
    names = set()
    hashes = set()

    print(f"\n===== SCANNING {split.upper()} =====")

    for path in sorted((root / split).glob("*.parquet")):

        print("Reading:", path.name, flush=True)

        pf = pq.ParquetFile(path)
        row_idx = -1

        for batch in pf.iter_batches(batch_size=8):

            for row in batch.to_pylist():
                row_idx += 1
                stats["raw_images"] += 1

                name = row["fileName"]
                raw = row["image"]["bytes"]
                sha = hashlib.sha256(raw).hexdigest()

                names.add(name)

                if name in blocked_names or sha in blocked_hashes:
                    stats["cross_split_excluded"] += 1
                    hashes.add(sha)
                    continue

                if sha in hashes:
                    stats["duplicate_content"] += 1
                    continue

                hashes.add(sha)

                try:
                    with Image.open(BytesIO(raw)) as im:
                        im.load()
                        w, h = im.size
                        fmt = im.format
                except Exception:
                    stats["invalid_image"] += 1
                    continue

                ext = {
                    "JPEG": ".jpg",
                    "PNG": ".png",
                    "WEBP": ".webp",
                }.get(fmt, ".img")

                dest = image_root / split / (sha + ext)
                pairs = []

                for ai, ann in enumerate(row["annotations"] or []):

                    b = ann.get("bbox", [])

                    if (
                        len(b) != 4
                        or not all(math.isfinite(v) for v in b)
                        or not (
                            0 <= b[0] < b[2] <= w
                            and 0 <= b[1] < b[3] <= h
                        )
                    ):
                        stats["invalid_bbox"] += 1
                        continue

                    norm = [
                        b[0] / w * 1000,
                        b[1] / h * 1000,
                        b[2] / w * 1000,
                        b[3] / h * 1000,
                    ]

                    for ei, expr in enumerate(
                        ann.get("expressions", [])
                    ):
                        if not isinstance(expr, str) or not expr.strip():
                            continue

                        pairs.append({
                            "sample_id": f"skyfind_{sha[:20]}_{ai}_{ei}",
                            "source": "skyfind",
                            "split": split,
                            "image_id": int(sha[:15], 16),
                            "image_path": str(dest),
                            "width": w,
                            "height": h,
                            "query": expr,
                            "prompt": expr + (
                                '\nReturn only one JSON object in the '
                                'format {"bbox": [x1, y1, x2, y2]}. '
                                'Use normalized coordinates from 0 to 1000.'
                            ),
                            "bbox_xyxy_px": b,
                            "bbox_norm": norm,
                        })

                if pairs:
                    current.append({
                        "file": path,
                        "row": row_idx,
                        "dest": dest,
                        "sha": sha,
                        "pairs": pairs,
                    })

                    stats["valid_images"] += 1
                    stats["valid_expressions"] += len(pairs)

    blocked_names.update(names)
    blocked_hashes.update(hashes)

    groups[split] = current
    report[split] = dict(stats)

    print(json.dumps(dict(stats), indent=2))


def eval_sample(pool, n):
    pool = pool.copy()
    rng.shuffle(pool)

    return [
        rng.choice(g["pairs"])
        for g in pool[:n]
    ]


# 验证集每张图片抽取一个目标
val500 = eval_sample(groups["validation"], 500)
assert len(val500) == 500

val100 = val500[:100]

# 测试集每张图片抽取一个目标
test2000 = eval_sample(groups["test"], 2000)

# 按原始训练分片和图片划分 SFT / GRPO
by_shard = defaultdict(list)

for g in groups["train"]:
    by_shard[g["file"]].append(g)

sft_groups = []
grpo_groups = []

for shard, pool in by_shard.items():
    rng.shuffle(pool)
    cut = int(len(pool) * 0.75)

    sft_groups.extend(pool[:cut])
    grpo_groups.extend(pool[cut:])


def train_sample(pool, n):
    pairs = [
        p
        for group in pool
        for p in group["pairs"]
    ]

    assert len(pairs) >= n, (
        f"Available: {len(pairs)}, required: {n}"
    )

    return rng.sample(pairs, n)


sft = train_sample(sft_groups, 10000)
grpo = train_sample(grpo_groups, 3000)

datasets = {
    "skyfind_val_100": val100,
    "skyfind_val_500": val500,
    "skyfind_test_2000": test2000,
    "skyfind_sft_train": sft,
    "skyfind_grpo_train": grpo,
}

# 验证各正式数据集没有图片重叠
from itertools import combinations

formal = {
    k: {p["image_id"] for p in v}
    for k, v in datasets.items()
    if k != "skyfind_val_100"
}

for a, b in combinations(formal, 2):
    assert not (formal[a] & formal[b]), (a, b)

# 只提取最终采用的图片
wanted_dest = {
    p["image_path"]
    for rows in datasets.values()
    for p in rows
}

wanted = defaultdict(dict)

for pool in groups.values():
    for g in pool:
        if str(g["dest"]) in wanted_dest:
            wanted[g["file"]][g["row"]] = g

written = 0

print("\n===== EXTRACTING SELECTED IMAGES =====")

for path, selected in wanted.items():

    print("Extracting:", path.name, flush=True)

    row_idx = -1

    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=8,
        columns=["image"]
    ):
        for row in batch.to_pylist():

            row_idx += 1

            if row_idx not in selected:
                continue

            g = selected[row_idx]
            raw = row["image"]["bytes"]

            assert hashlib.sha256(raw).hexdigest() == g["sha"]

            with Image.open(BytesIO(raw)) as im:
                im.load()

            g["dest"].parent.mkdir(
                parents=True, exist_ok=True
            )

            g["dest"].write_bytes(raw)

            written += 1

            if written % 200 == 0:
                print(
                    f"Extracted {written}/{len(wanted_dest)}",
                    flush=True
                )

assert written == len(wanted_dest)

print("\n===== FINAL DATASETS =====")

for name, rows in datasets.items():

    path = output / (name + ".jsonl")

    with path.open("w") as f:
        for row in rows:
            f.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

    print(
        name,
        "samples:", len(rows),
        "images:", len({r["image_id"] for r in rows})
    )

    report[name] = {
        "samples": len(rows),
        "images": len({r["image_id"] for r in rows}),
    }

Path("reports").mkdir(exist_ok=True)

Path("reports/skyfind_prepare.json").write_text(
    json.dumps(report, indent=2)
)

print("\nDataset preparation: PASSED")
