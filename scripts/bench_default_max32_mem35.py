import base64
import json
import time
import mimetypes
import threading
import requests
import numpy as np

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8000/v1/chat/completions"

# 先用20条样本快速实验
NUM_SAMPLES = 96

# 线程独立的 HTTP Session
local = threading.local()


def get_session():
    if not hasattr(local, "session"):
        local.session = requests.Session()
        local.session.trust_env = False

    return local.session


# 1. 提前准备请求，避免磁盘读取混入压测时间
payloads = []

with open("data/processed/skyfind_val_100.jsonl") as f:

    rows = [
        json.loads(line)
        for line in f
    ][:NUM_SAMPLES]

for row in rows:

    path = Path(row["image_path"])

    encoded = base64.b64encode(
        path.read_bytes()
    ).decode("utf-8")

    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"

    payloads.append({
        "model": "spatial-vlm",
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
                    "text": row["prompt"]
                }
            ]
        }],
        "temperature": 0,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {
            "include_usage": True
        }
    })


# 2. 单个请求的推理函数
def infer(payload):

    first = None
    usage = {}
    parts = []

    start = time.perf_counter()

    try:
        with get_session().post(
            URL,
            json=payload,
            stream=True,
            timeout=120
        ) as response:

            response.raise_for_status()

            for line in response.iter_lines(chunk_size=1):

                if not line.startswith(b"data:"):
                    continue

                data = line[5:].strip()

                if data == b"[DONE]":
                    break

                event = json.loads(data)

                if event.get("usage"):
                    usage = event["usage"]

                for choice in event.get("choices", []):

                    text = choice.get("delta", {}).get("content")

                    if text:

                        if first is None:
                            first = time.perf_counter()

                        parts.append(text)

        end = time.perf_counter()

        if first is None:
            raise RuntimeError("Empty response")

        tokens = usage.get("completion_tokens", 0)

        return {
            "success": True,
            "latency": (end-start)*1000,
            "ttft": (first-start)*1000,
            "tpot": (
                (end-first)/(tokens-1)*1000
                if tokens > 1 else None
            ),
            "tokens": tokens,
            "answer": "".join(parts)
        }

    except Exception as exc:
        return {
            "success": False,
            "error": str(exc)
        }


# 3. 指定并发数量进行压测
def benchmark(concurrency):

    # 使用同一线程池预热与压测
    with ThreadPoolExecutor(
        max_workers=concurrency
    ) as pool:

        list(pool.map(
            infer,
            payloads[:concurrency]
        ))

        start = time.perf_counter()

        results = list(pool.map(
            infer,
            payloads
        ))

        elapsed = time.perf_counter() - start

    valid = [r for r in results if r["success"]]

    if not valid:
        raise RuntimeError(
            f"All requests failed: {results[:2]}"
        )

    latencies = [r["latency"] for r in valid]
    ttfts = [r["ttft"] for r in valid]
    tpots = [
        r["tpot"] for r in valid
        if r["tpot"] is not None
    ]

    total_tokens = sum(r["tokens"] for r in valid)

    return {
        "concurrency": concurrency,
        "success": len(valid),
        "failed": len(results)-len(valid),
        "runtime_s": elapsed,
        "qps": len(valid)/elapsed,
        "output_tps": total_tokens/elapsed,
        "mean_latency_ms": float(np.mean(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "mean_ttft_ms": float(np.mean(ttfts)),
        "mean_tpot_ms": float(np.mean(tpots)) if tpots else None
    }


# 4. 依次测试不同并发数量
print("===== FULL DATASET WARMUP =====")

with ThreadPoolExecutor(max_workers=8) as pool:
    warmup = list(pool.map(infer, payloads))

assert all(r["success"] for r in warmup)

summary = []


for run, concurrency in enumerate([8, 16, 32, 32, 16, 8], 1):

    print(f"\n===== CONCURRENCY {concurrency} =====")

    result = benchmark(concurrency)

    result["run"] = run
    summary.append(result)

    print(json.dumps(result, indent=2))


# 5. 保存结果
out = Path("experiments/bench/default_max32_mem35")
out.mkdir(parents=True, exist_ok=True)

(out / "metrics.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nBenchmark finished.")
