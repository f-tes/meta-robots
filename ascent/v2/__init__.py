"""ASCENT v2 modular components (feature-flagged via V2_* env vars)."""

from .config import V2Config, get_v2_config
from .vlm_client import V2VLMClient, extract_json_object
from .verify_before_stop import (
    CONTRASTIVE_RULES,
    RejectedFPRegistry,
    VerifyBeforeStop,
    VerifyResult,
    normalize_category,
)
from .stair_guard import LandingAreaStairGuard
from .waypoint_graph import (
    UnifiedWaypointGraph,
    VisualSoMPlanner,
    WaypointNode,
    project_bbox_median_depth_to_3d,
    snap_to_navigable_standoff,
)

__all__ = [
    "V2Config",
    "get_v2_config",
    "V2VLMClient",
    "extract_json_object",
    "CONTRASTIVE_RULES",
    "RejectedFPRegistry",
    "VerifyBeforeStop",
    "VerifyResult",
    "normalize_category",
    "LandingAreaStairGuard",
    "UnifiedWaypointGraph",
    "VisualSoMPlanner",
    "WaypointNode",
    "project_bbox_median_depth_to_3d",
    "snap_to_navigable_standoff",
]
