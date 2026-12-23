import argparse
import base64
import json
import time
import mimetypes
import sys
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plugins.grounding_reward import parse_bbox, iou


def load_data(path):
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def infer(session, sample, url, model):

    start = time.perf_counter()

    path = Path(sample["image_path"])
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    image_b64 = base64.b64encode(path.read_bytes()).decode()

    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime};base64,{image_b64}"
                    }
                },
                {
                    "type": "text",
                    "text": sample["prompt"]
                }
            ]
        }],
        "temperature": 0,
        "max_tokens": 128
    }

    response = session.post(
        url,
        json=payload,
        timeout=300
    )

    response.raise_for_status()
    result = response.json()

    elapsed = (time.perf_counter() - start) * 1000

    prediction = result["choices"][0]["message"]["content"]
    bbox = parse_bbox(prediction)
    gt = sample["bbox_norm"]

    score = iou(bbox, gt) if bbox is not None else 0.0

    usage = result.get("usage", {})

    return {
        "sample_id": sample["sample_id"],
        "prediction": prediction,
        "bbox_pred": bbox,
        "bbox_gt": gt,
        "iou": score,
        "valid_json": bbox is not None,
        "latency_ms": elapsed,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0)
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="spatial-vlm")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/v1/chat/completions"
    )

    parser.add_argument("--warmup-data", default=None)
    parser.add_argument("--warmup", type=int, default=3)

    args = parser.parse_args()

    samples = load_data(args.data)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    session = requests.Session()

    if args.warmup_data:
        warmup = load_data(args.warmup_data)[:args.warmup]
        print("Warming up...", flush=True)

        for sample in warmup:
            infer(session, sample, args.url, args.model)

    results = []

    print(f"Evaluating {len(samples)} samples...", flush=True)

    start = time.perf_counter()

    with (out / "predictions.jsonl").open("w") as f:

        for idx, sample in enumerate(samples, 1):

            r = infer(session, sample, args.url, args.model)

            results.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()

            mean_iou = np.mean([x["iou"] for x in results])

            print(
                f"[{idx}/{len(samples)}] "
                f"IoU={r['iou']:.4f} "
                f"Mean IoU={mean_iou:.4f} "
                f"Latency={r['latency_ms']:.1f}ms",
                flush=True
            )

    runtime = time.perf_counter() - start

    ious = np.array([r["iou"] for r in results])
    latencies = np.array([r["latency_ms"] for r in results])

    metrics = {
        "engine": "vllm",
        "model": args.model,
        "dataset": args.data,
        "num_samples": len(results),
        "acc_at_0.5": float(np.mean(ious >= 0.5)),
        "acc_at_0.75": float(np.mean(ious >= 0.75)),
        "mean_iou": float(np.mean(ious)),
        "valid_json_rate": float(np.mean(
            [r["valid_json"] for r in results]
        )),
        "mean_latency_ms": float(np.mean(latencies)),
        "p50_latency_ms": float(np.percentile(latencies, 50)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "mean_prompt_tokens": float(np.mean(
            [r["prompt_tokens"] for r in results]
        )),
        "mean_completion_tokens": float(np.mean(
            [r["completion_tokens"] for r in results]
        )),
        "total_runtime_s": runtime,
        "request_throughput": len(results) / runtime,
        "concurrency": 1
    }

    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )

    print("\n===== FINAL METRICS =====")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
