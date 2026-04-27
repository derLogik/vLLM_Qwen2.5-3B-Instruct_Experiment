#!/bin/bash
# vLLM Server 启动脚本
# 用于在 Docker 中启动 Qwen2.5-3B-Instruct 模型服务

docker run --gpus all \
  -v 'c:\Users\lians\qwen_model:/model' \
  -p 8000:8000 \
  -e HF_HOME=/model \
  --shm-size=8g \
  vllm/vllm-openai:latest \
  /model/Qwen2___5-3B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85
