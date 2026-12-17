#!/usr/bin/env bash
# Run B: Run A + Unified 3D WaypointGraph (Frontiers U ObjectNodes U Portals) + Visual SoM VLM planner (retires Places365 + RAM++)
set -euo pipefail

cd /workspace/meta-robots
SPLIT="${1:-val_200_t7}"
CANDIDATE="${2:-tracks/t9/runs/run_b}"

export V2_RUN_NAME="run_b"
export V2_VLM_URL="${V2_VLM_URL:-http://localhost:8000/v1}"
export V2_VLM_MODEL="${V2_VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
export V2_FIX_DP7_DP8=1
export V2_USE_VLM_FOR_LLM=1
export V2_VERIFY_BEFORE_STOP=1
export V2_REJECT_RADIUS_M=0.75
export V2_LANDING_STAIR_GUARD=1
export V2_MIN_LANDING_AREA_M2=2.5
export V2_USE_WAYPOINT_GRAPH=1
export V2_RETIRE_PLACES_RAM=1
export V2_OBJECT_DEDUP_RADIUS_M=0.85

/venv/habitat_clean/bin/python tracks/t9/scripts/run_eval.py \
  --candidate "${CANDIDATE}" \
  --split "${SPLIT}" \
  --extra-overrides 'habitat_baselines.eval.video_option=[]' "${@:3}"
