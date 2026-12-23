# Spatial-VLM

面向复杂视觉场景的多模态大模型后训练与高性能推理系统。

## Technical Stack

- Qwen3-VL-4B-Instruct
- LoRA SFT + GRPO
- PyTorch + MS-SWIFT
- SkyFind + RefCOCOg
- vLLM + Prometheus
- Gradio

## Training

- SFT samples: 10000
- GRPO samples: 3000
- Trainable LoRA parameters: 66.06M
- GPU: NVIDIA RTX PRO 6000 Blackwell

## SkyFind Test500

| Model | Mean IoU | Acc@0.5 | Acc@0.75 |
|---|---:|---:|---:|
| Base | 0.5331 | 0.644 | 0.366 |
| SFT | 0.7463 | 0.880 | 0.716 |
| SFT+GRPO | 0.7468 | 0.878 | 0.722 |

## RefCOCOg Test500

| Model | Mean IoU | Acc@0.5 | Acc@0.75 |
|---|---:|---:|---:|
| Base | 0.8237 | 0.886 | 0.814 |
| SFT | 0.8126 | 0.876 | 0.804 |
| SFT+GRPO | 0.8143 | 0.878 | 0.804 |

## Inference Optimization

- Scheduler throughput improvement: 86.7%
- Eager warm-cache throughput: 59.42 QPS
- Output throughput: 1420.53 tokens/s
- KV Cache memory reduction: 37.7%
- Prefix Cache speedup: 3.85x on repeated requests

## Demo

Start the trained model with vLLM and run app/demo.py.

## Results

See reports/results for experimental metrics.

Datasets and model weights are not included.
EOFcd "$HOME/projects/spatial-vlm"

cat > README.md <<'EOF'
# Spatial-VLM

面向复杂视觉场景的多模态大模型后训练与高性能推理系统。

## Technical Stack

- Qwen3-VL-4B-Instruct
- LoRA SFT + GRPO
- PyTorch + MS-SWIFT
- SkyFind + RefCOCOg
- vLLM + Prometheus
- Gradio

## Training

- SFT samples: 10000
- GRPO samples: 3000
- Trainable LoRA parameters: 66.06M
- GPU: NVIDIA RTX PRO 6000 Blackwell

## SkyFind Test500

| Model | Mean IoU | Acc@0.5 | Acc@0.75 |
|---|---:|---:|---:|
| Base | 0.5331 | 0.644 | 0.366 |
| SFT | 0.7463 | 0.880 | 0.716 |
| SFT+GRPO | 0.7468 | 0.878 | 0.722 |

## RefCOCOg Test500

| Model | Mean IoU | Acc@0.5 | Acc@0.75 |
|---|---:|---:|---:|
| Base | 0.8237 | 0.886 | 0.814 |
| SFT | 0.8126 | 0.876 | 0.804 |
| SFT+GRPO | 0.8143 | 0.878 | 0.804 |

## Inference Optimization

- Scheduler throughput improvement: 86.7%
- Eager warm-cache throughput: 59.42 QPS
- Output throughput: 1420.53 tokens/s
- KV Cache memory reduction: 37.7%
- Prefix Cache speedup: 3.85x on repeated requests

## Demo

Start the trained model with vLLM and run app/demo.py.

## Results

See reports/results for experimental metrics.

Datasets and model weights are not included.
