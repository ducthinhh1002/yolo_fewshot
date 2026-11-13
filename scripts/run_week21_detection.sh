#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
while pgrep -x 'VLLM:Engine' >/dev/null; do sleep 3; done
.venv/bin/python scripts/monitor_remote_job.py --output runs/week21/devit/memory_process.json -- .venv-devit/bin/python scripts/run_devit_smoke.py --config configs/week21_detection.json
.venv-devit/bin/python scripts/evaluate_devit_smoke.py --directory runs/week21/devit
.venv/bin/python scripts/monitor_remote_job.py --output runs/week21/yolo_matched/memory_process.json -- .venv/bin/python scripts/run_matched_yolo.py
.venv-devit/bin/python scripts/evaluate_devit_smoke.py --directory runs/week21/yolo_matched
.venv/bin/python scripts/monitor_remote_job.py --output runs/week21/demo_verification_memory.json -- .venv/bin/python scripts/verify_week21.py
echo "Week21 model and demo jobs complete"
