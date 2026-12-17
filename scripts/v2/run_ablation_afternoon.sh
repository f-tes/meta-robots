#!/usr/bin/env bash
# Offline VerifyBeforeStop benchmark on all 39 saved val_200 false-positive videos
set -euo pipefail
cd /workspace/meta-robots
/venv/vllm/bin/python scripts/v2/run_ablation_offline_verify.py "$@"
