import json
import random
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

rng = random.Random(42)

out = Path("reports/dataset_preview")
out.mkdir(parents=True, exist_ok=True)

sources = {
    "sft": "sft_train_3000.jsonl",
    "grpo": "grpo_train_1000.jsonl",
    "val": "val_500.jsonl",
}

for name, filename in sources.items():

    path = Path("data/processed") / filename

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]

    rng.shuffle(rows)

    selected = []
    seen = set()

    for row in rows:

        if row["image_id"] in seen:
            continue

        selected.append(row)
        seen.add(row["image_id"])

        if len(selected) == 10:
            break

    for i, row in enumerate(selected):

        image = Image.open(row["image_path"]).convert("RGB")

        assert image.size == (row["width"], row["height"])

        draw = ImageDraw.Draw(image)

        draw.rectangle(
            row["bbox_xyxy_px"],
            outline="lime",
            width=4,
        )

        image = ImageOps.contain(image, (640, 480))

        canvas = Image.new(
            "RGB",
            (640, 570),
            "white",
        )

        canvas.paste(image, (0, 0))

        draw = ImageDraw.Draw(canvas)

        caption = textwrap.fill(row["query"], width=75)

        draw.text(
            (10, 490),
            caption,
            fill="black",
        )

        canvas.save(out / f"{name}_{i:02d}.jpg")

print("Saved 30 preview images:", out)
