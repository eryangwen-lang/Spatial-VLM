import json
import time
import base64
import mimetypes
import requests
from pathlib import Path

# 1. 读取一条真实 SkyFind 样本
with open("data/processed/skyfind_val_100.jsonl") as f:
    sample = json.loads(f.readline())

image_path = Path(sample["image_path"])

# 2. 将图片转换为 Base64
image_base64 = base64.b64encode(
    image_path.read_bytes()
).decode("utf-8")

mime = mimetypes.guess_type(str(image_path))[0] or "image/jpeg"

image_url = f"data:{mime};base64,{image_base64}"

# 3. 构造 OpenAI 格式请求
payload = {
    "model": "spatial-vlm",
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_url
                    }
                },
                {
                    "type": "text",
                    "text": sample["prompt"]
                }
            ]
        }
    ],
    "temperature": 0,
    "max_tokens": 128,
    "stream": False
}

# 4. 创建 HTTP 客户端
session = requests.Session()
session.trust_env = False


# 启用流式响应
payload["stream"] = True
payload["stream_options"] = {"include_usage": True}

first_time = None
last_time = None
parts = []
usage = {}

start = time.perf_counter()

with session.post(
    "http://127.0.0.1:8000/v1/chat/completions",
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

            content = choice.get("delta", {}).get("content")

            if content:

                now = time.perf_counter()

                if first_time is None:
                    first_time = now

                last_time = now
                parts.append(content)

                print(content, end="", flush=True)

end = time.perf_counter()

answer = "".join(parts)
output_tokens = usage.get("completion_tokens")

print("\\n\\n===== STREAM METRICS =====")
print("Answer:", answer)
print("Ground Truth:", sample["bbox_norm"])
print("Prompt Tokens:", usage.get("prompt_tokens"))
print("Output Tokens:", output_tokens)

print("E2E Latency (ms):", round((end-start)*1000, 3))

if first_time is not None:
    ttft = first_time - start

    print("TTFT (ms):", round(ttft*1000, 3))

    if output_tokens and output_tokens > 1:
        tpot = (end-first_time)/(output_tokens-1)
        print("TPOT (ms/token):", round(tpot*1000, 3))

if output_tokens:
    print("E2E Output TPS:", round(output_tokens/(end-start), 3))
