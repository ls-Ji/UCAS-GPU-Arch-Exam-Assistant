#!/bin/zsh
# 国科大《GPU架构与编程》期末离线双引擎考场助手 · 一键启动脚本 (Apple Silicon M6 专版)
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/exam-system"

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
export GPU_KB_OFFLINE_ONLY=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export GPU_KB_USE_GPU="auto"
export GPU_KB_PROC_MODE="auto"
export GPU_KB_MULTI_AUDIT="1"

echo "================================================================"
echo "  国科大《GPU架构与编程》离线考场工作台 (M6 · 32GB 旗舰版)"
echo "  • 主力引擎: oMLX + Inkling 2 Mini (oQ4e-MTP + BF16 多模态视觉)"
echo "  • 独立热备: llama.cpp Metal + Qwen3-4B-Instruct"
echo "  • 纯静态零进程兜底页: exam-system/离线急救速查台.html"
echo "================================================================"
echo "正在启动本地服务并预热统一内存权重（全程 127.0.0.1 零外网请求）..."

if [ -x ".venv/bin/python" ]; then
  exec ".venv/bin/python" run.py "$@"
else
  exec python3 run.py "$@"
fi
