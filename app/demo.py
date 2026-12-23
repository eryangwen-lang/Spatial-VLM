import base64
import io
import json
import math
import mimetypes
import time
from pathlib import Path

import gradio as gr
import requests
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
API_URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "spatial-vlm"

DATASETS = {
    "SkyFind Test500":
        ROOT / "data/processed/final_eval/skyfind_test500.jsonl",
    "RefCOCOg Test500":
        ROOT / "data/processed/final_eval/refcocog_test500.jsonl",
}

ROWS = {
    name: [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    for name, path in DATASETS.items()
}


def valid_bbox(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False

    if not all(
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(x)
        for x in box
    ):
        return False

    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000


def parse_bbox(text):
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1])

    try:
        obj = json.loads(text)
        box = obj.get("bbox") if isinstance(obj, dict) else None
        return box if valid_bbox(box) else None
    except (ValueError, TypeError):
        return None


def compute_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def draw_boxes(image, pred=None, gt=None):
    image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(image)

    w, h = image.size
    line_width = max(2, round(min(w, h) / 180))

    try:
        font = ImageFont.truetype(
            "DejaVuSans.ttf",
            max(14, round(min(w, h) / 35))
        )
    except OSError:
        font = ImageFont.load_default()

    def draw_one(box, color, label):
        if not valid_bbox(box):
            return

        x1, y1, x2, y2 = box

        coords = (
            x1 * (w - 1) / 1000,
            y1 * (h - 1) / 1000,
            x2 * (w - 1) / 1000,
            y2 * (h - 1) / 1000,
        )

        draw.rectangle(
            coords,
            outline=color,
            width=line_width
        )

        tx = coords[0]
        ty = max(0, coords[1] - 25)

        draw.text(
            (tx, ty),
            label,
            fill=color,
            font=font,
            stroke_width=2,
            stroke_fill="black"
        )

    draw_one(gt, "#38BDF8", "Ground Truth")
    draw_one(pred, "#22C55E", "Prediction")

    return image


def request_model(image_bytes, mime, prompt):
    encoded = base64.b64encode(image_bytes).decode()

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{encoded}"
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ],
        "temperature": 0,
        "max_tokens": 128,
        "stream": False
    }

    try:
        with requests.Session() as session:
            session.trust_env = False

            start = time.perf_counter()

            response = session.post(
                API_URL,
                json=payload,
                timeout=120
            )

            response.raise_for_status()
            result = response.json()

            latency = (time.perf_counter() - start) * 1000

    except requests.RequestException as exc:
        raise gr.Error(f"vLLM API request failed: {exc}")

    answer = result["choices"][0]["message"]["content"] or ""
    bbox = parse_bbox(answer)

    usage = result.get("usage", {})

    metrics = {
        "model": "SpatialVLM-SFT-GRPO-500",
        "valid_bbox": bbox is not None,
        "bbox": bbox,
        "latency_ms": round(latency, 2),
        "prompt_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
    }

    return answer, bbox, metrics


def predict_custom(image, query):
    if image is None:
        raise gr.Error("请先上传图片")

    if not query or not query.strip():
        raise gr.Error("请输入目标描述")

    image = image.convert("RGB")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    prompt = (
        query.strip()
        + '\nReturn only one JSON object in the format '
        + '{"bbox": [x1, y1, x2, y2]}. '
        + 'Use normalized coordinates from 0 to 1000.'
    )

    answer, bbox, metrics = request_model(
        buffer.getvalue(),
        "image/png",
        prompt
    )

    return draw_boxes(image, bbox), answer, metrics


def predict_dataset(dataset, index):
    rows = ROWS[dataset]
    index = int(index)

    if not 0 <= index < len(rows):
        raise gr.Error("样本编号超出范围")

    row = rows[index]

    image_path = Path(row["image_path"])
    image_bytes = image_path.read_bytes()

    with Image.open(image_path) as im:
        image = im.convert("RGB")

    mime = (
        mimetypes.guess_type(str(image_path))[0]
        or "image/jpeg"
    )

    answer, bbox, metrics = request_model(
        image_bytes,
        mime,
        row["prompt"]
    )

    gt = row["bbox_norm"]

    metrics["sample_id"] = row["sample_id"]
    metrics["ground_truth"] = gt

    metrics["iou"] = (
        round(compute_iou(bbox, gt), 4)
        if valid_bbox(bbox) and valid_bbox(gt)
        else 0.0
    )

    return (
        draw_boxes(image, bbox, gt),
        row["query"],
        answer,
        metrics
    )


with gr.Blocks(title="Spatial-VLM") as demo:

    gr.Markdown(
        """
# Spatial-VLM
复杂视觉场景自然语言定位系统

Qwen3-VL-4B · LoRA SFT · GRPO · vLLM

绿色：预测边界框　|　蓝色：真实边界框
"""
    )

    with gr.Tab("自由定位"):

        with gr.Row():

            with gr.Column():

                image_input = gr.Image(
                    type="pil",
                    label="上传图片"
                )

                query_input = gr.Textbox(
                    label="目标描述",
                    placeholder="Locate the white car on the left."
                )

                run_button = gr.Button(
                    "执行视觉定位",
                    variant="primary"
                )

            with gr.Column():

                image_output = gr.Image(label="定位结果")

                raw_output = gr.Textbox(
                    label="模型原始输出"
                )

                metrics_output = gr.JSON(
                    label="推理性能指标"
                )

        run_button.click(
            predict_custom,
            inputs=[image_input, query_input],
            outputs=[image_output, raw_output, metrics_output]
        )

    with gr.Tab("独立测试集演示"):

        with gr.Row():

            with gr.Column():

                dataset_input = gr.Dropdown(
                    choices=list(DATASETS.keys()),
                    value="SkyFind Test500",
                    label="选择数据集"
                )

                index_input = gr.Slider(
                    minimum=0,
                    maximum=499,
                    step=1,
                    value=0,
                    label="样本编号"
                )

                dataset_button = gr.Button(
                    "运行测试样本",
                    variant="primary"
                )

                query_display = gr.Textbox(
                    label="数据集原始指令"
                )

            with gr.Column():

                dataset_image = gr.Image(
                    label="预测框与真实框"
                )

                dataset_raw = gr.Textbox(
                    label="模型原始输出"
                )

                dataset_metrics = gr.JSON(
                    label="IoU 与推理指标"
                )

        dataset_button.click(
            predict_dataset,
            inputs=[dataset_input, index_input],
            outputs=[
                dataset_image,
                query_display,
                dataset_raw,
                dataset_metrics
            ]
        )


if __name__ == "__main__":
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )
