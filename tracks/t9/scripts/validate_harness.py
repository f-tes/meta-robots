#!/usr/bin/env python3
"""validate_harness.py — Validate a Track9Harness candidate directory."""

import importlib.util
import sys
from pathlib import Path

REQUIRED_METHODS = [
    "apply",
    "compute_frontier_value",
    "should_trigger_llm",
    "should_trigger_multifloor_llm",
    "filter_diverse_frontiers",
    "build_intrafloor_prompt",
    "build_interfloor_prompt",
    "parse_intrafloor_response",
    "parse_interfloor_response",
    "select_stair_waypoint",
    "get_value_map_fusion_type",
    "update_value_map",
    "should_attempt_floor_switch",
    "custom_stair_approach",
    "should_abort_stair_attempt",
    "post_floor_transition",
    "on_stair_approach",
    "build_exploration_memory",
    "on_frontier_exhausted",
    "on_frontier_evaluated",
    "get_llm_config",
    "augment_intrafloor_prompt",
    "augment_interfloor_prompt",
    "on_llm_call",
    "should_force_floor_switch_by_coverage",
    "get_floor_switch_target",
    "on_episode_start",
    "log_step",
    "should_stop",
    "filter_object_detections",
    "replace_policy",
    "on_pointnav_failure",
]

REQUIRED_META_KEYS = [
    "TARGET_FAILURE_CLASSES",
    "TARGET_SCENES",
    "HYPOTHESIS",
    "MECHANISM",
    "PREDICTED_CHANGE",
    "PREDICTED_SR_DELTA",
    "WHY_THIS_WILL_WORK",
    "WHY_ALTERNATIVES_REJECTED",
    "FALSIFIABILITY_CHECK",
]


def main():
    if len(sys.argv) < 2:
        print("Usage: validate_harness.py <candidate_dir_or_harness_dir>")
        sys.exit(1)

    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    p = Path(sys.argv[1]).resolve()
    hdir = p if (p / "__init__.py").exists() else (p / "harness")
    init_py = hdir / "__init__.py"
    if not init_py.exists():
        print(f"FAIL: {init_py} not found")
        sys.exit(1)

    parent = str(hdir.parent)
    pkg = hdir.name
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(pkg, str(init_py), submodule_search_locations=[str(hdir)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg] = mod
    spec.loader.exec_module(mod)

    if not hasattr(mod, "Track9Harness"):
        print("FAIL: Track9Harness class missing in __init__.py")
        sys.exit(1)

    inst = mod.Track9Harness()
    missing = [m for m in REQUIRED_METHODS if not callable(getattr(inst, m, None))]
    if missing:
        print(f"FAIL: Missing methods on Track9Harness: {missing}")
        sys.exit(1)

    meta_py = hdir / "meta.py"
    if meta_py.exists():
        meta_text = meta_py.read_text()
        missing_meta = [k for k in REQUIRED_META_KEYS if k not in meta_text]
        if missing_meta:
            print(f"WARN: meta.py missing keys: {missing_meta}")
    else:
        print("WARN: meta.py not found")

    # Sanity check DP7/DP8 1-based -> 0-based fix
    idx0, reason = inst.parse_intrafloor_response('{"Index": 3, "Reason": "bedroom"}', 3)
    assert idx0 == 2 and reason != "parse_failed", f"DP7 off-by-one check failed: {(idx0, reason)}"
    fl, freason = inst.parse_interfloor_response('{"Index": 2, "Reason": "upstairs"}', 1, 2)
    assert fl == 2 and freason != "parse_failed", f"DP8 floor check failed: {(fl, freason)}"

    print(f"OK: Track9Harness validated ({len(REQUIRED_METHODS)} methods + DP7/DP8 checks passed) at {hdir}")


if __name__ == "__main__":
    main()
