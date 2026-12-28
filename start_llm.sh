#!/usr/bin/env bash
exec mlx_lm.server \
  --model mlx-community/Qwen3.5-9B-4bit \
  --host 127.0.0.1 \
  --port 8080 \
  --max-tokens 2048 \
  --prefill-step-size 512 \
  --prompt-cache-size 4 \
  --prompt-cache-bytes 2147483648 \
  --chat-template-args '{"enable_thinking":false}' \
  --log-level INFO
