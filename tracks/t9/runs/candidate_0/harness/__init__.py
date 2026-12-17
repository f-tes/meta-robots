"""
Track9Harness — ASCENT v2 directory-based harness package (built on T7 candidate_10).

Feature flags (V2_* env vars, read via ascent.v2.config.get_v2_config()):
  - V2_FIX_DP7_DP8=1        : 1-based -> 0-based JSON Index fix + accurate parsed_ok logging
  - V2_USE_VLM_FOR_LLM=1    : Route planner LLM calls to Qwen2.5-VL-7B vLLM on port 8000
  - V2_VERIFY_BEFORE_STOP=1 : Side-by-side VerifyBeforeStop + 3D RejectedFPRegistry (r=0.75m)
  - V2_LANDING_STAIR_GUARD=1: Block climb_stair_success if BFS navigable floor area < 2.5 m^2
  - V2_USE_WAYPOINT_GRAPH=0 : Run B Unified 3D WaypointGraph + Visual SoM VLM planner (retires Places365 + RAM++)
"""

from .patch import PatchMixin
from .stair import StairMixin
from .frontier import FrontierMixin
from .llm import LLMMixin
from .floor import FloorMixin
from .hooks import HooksMixin
from .dps import DPMixin


class Track9Harness(
    PatchMixin,
    StairMixin,
    FrontierMixin,
    LLMMixin,
    FloorMixin,
    HooksMixin,
    DPMixin,
):
    """Assembled Track9Harness — all 32 baseline methods + v2 feature-flagged architecture."""

    def __init__(self):
        self._ep_counter = 0
        self._telemetry_path = None

    def _write_telemetry(self, record: dict) -> None:
        import json
        import os

        path = (
            os.environ.get("ASCENT_T9_TELEMETRY_PATH")
            or os.environ.get("ASCENT_T8_TELEMETRY_PATH")
            or os.environ.get("ASCENT_T7_TELEMETRY_PATH")
        )
        if not path:
            return
        try:
            with open(path, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception:
            pass
