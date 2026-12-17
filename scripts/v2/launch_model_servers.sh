#!/usr/bin/env bash
# Launch the 5 ASCENT vision model servers on GPU 1 (ports 13182..13186).
# (Port 13181 Qwen2.5-7B is retired — replaced by Qwen2.5-VL-7B vLLM on GPU 0 :8000.)
set -euo pipefail

cd /workspace/meta-robots
PY=/venv/habitat_clean/bin/python
TORCH_LIB=$($PY -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
SRV_LD="${TORCH_LIB}:/venv/habitat_clean/lib:${LD_LIBRARY_PATH:-}"

tmux kill-session -t ascent_models 2>/dev/null || true
tmux new-session -d -s ascent_models -n blip2 "cd /workspace/meta-robots && CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=${SRV_LD} ${PY} -u -m model_api.blip2itm_out --port 13182 2>&1 | tee /tmp/srv_blip2.log"
tmux new-window -t ascent_models -n sam "cd /workspace/meta-robots && CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=${SRV_LD} ${PY} -u -m model_api.sam_out --port 13183 2>&1 | tee /tmp/srv_sam.log"
tmux new-window -t ascent_models -n gdino "cd /workspace/meta-robots && CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=${SRV_LD} ${PY} -u -m model_api.grounding_dino_out --port 13184 2>&1 | tee /tmp/srv_gdino.log"
tmux new-window -t ascent_models -n ram "cd /workspace/meta-robots && CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=${SRV_LD} ${PY} -u -m model_api.ram_out --port 13185 2>&1 | tee /tmp/srv_ram.log"
tmux new-window -t ascent_models -n dfine "cd /workspace/meta-robots && CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=${SRV_LD} ${PY} -u -m model_api.dfine_out --port 13186 2>&1 | tee /tmp/srv_dfine.log"

echo "Started tmux session 'ascent_models' (ports 13182..13186 on GPU 1)."
