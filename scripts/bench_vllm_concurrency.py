import argparse
import base64
import json
import mimetypes
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plugins.grounding_reward import parse_bbox, iou

LOCAL = threading.local()


def get_session():
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    return LOCAL.session


def infer(sample, url, model):
    start = time.perf_counter()

    path = Path(sample["image_path"]).expanduser()
    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"

    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")

    payload = {
        "model": model,
        "messages": [{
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
                    "text": sample["prompt"]
                }
            ]
        }],
        "temperature": 0,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True}
    }

    first_token = None
    last_token = None
    parts = []
    usage = None
    done = False

    with get_session().post(
        url,
        json=payload,
        stream=True,
        timeout=300
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines(chunk_size=None):
            if not line or not line.startswith(b"data:"):
                continue

            raw = line[5:].strip()

            if raw == b"[DONE]":
                done = True
                break

            obj = json.loads(raw)

            if obj.get("error"):
                raise RuntimeError(obj["error"])

            if obj.get("usage"):
                usage = obj["usage"]

            for choice in obj.get("choices", []):
                content = choice.get("delta", {}).get("content")

                if content:
                    now = time.perf_counter()

                    if first_token is None:
                        first_token = now

                    last_token = now
                    parts.append(content)

    end = time.perf_counter()

    if not done or usage is None or first_token is None:
        raise RuntimeError("Incomplete stream response")

    prediction = "".join(parts)
    tokens = int(usage["completion_tokens"])

    bbox = parse_bbox(prediction)
    valid = bbox is not None

    score = (
        float(iou(bbox, sample["bbox_norm"]))
        if valid else 0.0
    )

    latency = end - start
    ttft = first_token - start

    tpot = (
        (last_token - first_token) / (tokens - 1)
        if tokens > 1 else None
    )

    return {
        "sample_id": sample["sample_id"],
        "prediction": prediction,
        "iou": score,
        "valid_json": valid,
        "latency_ms": latency * 1000,
        "ttft_ms": ttft * 1000,
        "tpot_ms": tpot * 1000 if tpot is not None else None,
        "prompt_tokens": int(usage["prompt_tokens"]),
        "completion_tokens": tokens
    }


def benchmark(samples, concurrency, url, model):
    results = []
    errors = []

    start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {
            executor.submit(infer, sample, url, model): sample
            for sample in samples
        }

        for idx, future in enumerate(as_completed(futures), 1):
            try:
                results.append(future.result())
            except Exception as exc:
                errors.append({
                    "sample_id": futures[future]["sample_id"],
                    "error": str(exc)
                })

            if idx % 20 == 0 or idx == len(samples):
                print(
                    f"[Concurrency={concurrency}] "
                    f"{idx}/{len(samples)} "
                    f"success={len(results)} "
                    f"errors={len(errors)}",
                    flush=True
                )

    elapsed = time.perf_counter() - start

    if not results:
        raise RuntimeError(f"All requests failed: {errors[:3]}")

    latency = [r["latency_ms"] for r in results]
    ttft = [r["ttft_ms"] for r in results]
    tpot = [
        r["tpot_ms"] for r in results
        if r["tpot_ms"] is not None
    ]

    metrics = {
        "concurrency": concurrency,
        "num_requests": len(samples),
        "successful_requests": len(results),
        "failed_requests": len(errors),
        "total_runtime_s": elapsed,
        "request_throughput": len(results) / elapsed,
        "output_token_throughput":
            sum(r["completion_tokens"] for r in results) / elapsed,
        "mean_latency_ms": float(np.mean(latency)),
        "p50_latency_ms": float(np.percentile(latency, 50)),
        "p95_latency_ms": float(np.percentile(latency, 95)),
        "mean_ttft_ms": float(np.mean(ttft)),
        "p95_ttft_ms": float(np.percentile(ttft, 95)),
        "mean_tpot_ms": float(np.mean(tpot)) if tpot else None,
        "mean_iou": sum(r["iou"] for r in results) / len(samples),
        "acc_at_0.5":
            sum(r["iou"] >= 0.5 for r in results) / len(samples),
        "acc_at_0.75":
            sum(r["iou"] >= 0.75 for r in results) / len(samples),
        "valid_json_rate":
            sum(r["valid_json"] for r in results) / len(samples)
    }

    return metrics, results, errors


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        default="data/processed/skyfind_val_100.jsonl"
    )
    parser.add_argument(
        "--out",
        default="experiments/bench/vllm_eager"
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/v1/chat/completions"
    )
    parser.add_argument("--model", default="spatial-vlm")
    parser.add_argument(
        "--concurrency",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8]
    )

    args = parser.parse_args()

    with open(args.data) as f:
        samples = [
            json.loads(line) for line in f if line.strip()
        ]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = []

    for concurrency in args.concurrency:
        print(f"\n===== CONCURRENCY {concurrency} =====")

        metrics, results, errors = benchmark(
            samples, concurrency, args.url, args.model
        )

        folder = out / f"c{concurrency}"
        folder.mkdir(exist_ok=True)

        for name, obj in [
            ("metrics.json", metrics),
            ("errors.json", errors)
        ]:
            (folder / name).write_text(
                json.dumps(obj, indent=2, ensure_ascii=False)
            )

        with open(folder / "predictions.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary.append(metrics)
        print(json.dumps(metrics, indent=2))

        (out / "summary.json").write_text(
            json.dumps(summary, indent=2)
        )

    print("\n===== BENCHMARK SUMMARY =====")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
