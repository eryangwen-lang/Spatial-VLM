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

# 5. 发送推理请求并计时
start = time.perf_counter()

response = session.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json=payload,
    timeout=120
)

end = time.perf_counter()

response.raise_for_status()
result = response.json()

# 6. 提取模型输出
answer = result["choices"][0]["message"]["content"]
usage = result.get("usage", {})

print("===== REQUEST =====")
print("Image:", image_path)
print("Query:", sample["query"])

print("\n===== RESPONSE =====")
print("Prediction:", answer)
print("Ground Truth:", sample["bbox_norm"])

print("\n===== PERFORMANCE =====")
print("Latency:", round((end - start) * 1000, 3), "ms")
print("Prompt Tokens:", usage.get("prompt_tokens"))
print("Completion Tokens:", usage.get("completion_tokens"))
print("Total Tokens:", usage.get("total_tokens"))
