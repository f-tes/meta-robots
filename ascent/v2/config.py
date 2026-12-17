"""Feature-flag configuration for ASCENT v2 (controlled via V2_* env vars)."""

from dataclasses import dataclass
import os


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass
class V2Config:
    # OpenAI-compatible vLLM endpoint hosting Qwen2.5-VL-7B-Instruct
    vlm_base_url: str
    vlm_model: str
    vlm_timeout_s: float

    # Run A core fixes
    fix_dp7_dp8: bool
    use_vlm_for_llm: bool
    verify_before_stop: bool
    reject_radius_m: float
    verify_max_rejects_per_ep: int
    landing_stair_guard: bool
    min_landing_area_m2: float

    # Run B: Unified 3D WaypointGraph + Visual SoM VLM planner
    use_waypoint_graph: bool
    retire_places_ram: bool
    object_dedup_radius_m: float
    object_min_conf: float
    standoff_min_m: float
    standoff_max_m: float
    som_max_nodes: int
    som_max_rgb_views: int

    # Optional run label
    run_name: str

    @classmethod
    def from_env(cls) -> "V2Config":
        use_wg = _env_bool("V2_USE_WAYPOINT_GRAPH", False)
        return cls(
            vlm_base_url=os.environ.get("V2_VLM_URL", "http://localhost:8000/v1").rstrip("/"),
            vlm_model=os.environ.get("V2_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct"),
            vlm_timeout_s=_env_float("V2_VLM_TIMEOUT", 30.0),
            fix_dp7_dp8=_env_bool("V2_FIX_DP7_DP8", True),
            use_vlm_for_llm=_env_bool("V2_USE_VLM_FOR_LLM", True),
            verify_before_stop=_env_bool("V2_VERIFY_BEFORE_STOP", True),
            reject_radius_m=_env_float("V2_REJECT_RADIUS_M", 0.75),
            verify_max_rejects_per_ep=_env_int("V2_VERIFY_MAX_REJECTS", 8),
            landing_stair_guard=_env_bool("V2_LANDING_STAIR_GUARD", True),
            min_landing_area_m2=_env_float("V2_MIN_LANDING_AREA_M2", 2.5),
            use_waypoint_graph=use_wg,
            retire_places_ram=_env_bool("V2_RETIRE_PLACES_RAM", use_wg),
            object_dedup_radius_m=_env_float("V2_OBJECT_DEDUP_RADIUS_M", 0.85),
            object_min_conf=_env_float("V2_OBJECT_MIN_CONF", 0.45),
            standoff_min_m=_env_float("V2_STANDOFF_MIN_M", 0.6),
            standoff_max_m=_env_float("V2_STANDOFF_MAX_M", 1.8),
            som_max_nodes=_env_int("V2_SOM_MAX_NODES", 12),
            som_max_rgb_views=_env_int("V2_SOM_MAX_RGB_VIEWS", 3),
            run_name=os.environ.get("V2_RUN_NAME", "run_b" if use_wg else "run_a"),
        )


def get_v2_config() -> V2Config:
    return V2Config.from_env()
