"""
meta.py — Track 9 baseline (candidate_0) metadata.

Built on T7 candidate_10 (SR=59.5% on val_200_t7) + ASCENT v2 clean architecture:
  - DP7/DP8 1-based -> 0-based JSON Index fix + accurate parsed_ok logging
  - VerifyBeforeStop + 3D RejectedFPRegistry (r=0.75m) using Qwen2.5-VL-7B
  - Landing-area stair guard (BFS navigable area >= 2.5 m^2)
  - Flag-gated Run B: Unified 3D WaypointGraph + Visual SoM VLM planner
"""

TARGET_FAILURE_CLASSES = [
    "false_positive",
    "premature_stair_success_split_landing",
    "llm_json_index_off_by_one",
]
TARGET_SCENES = [
    "4ok3usBNeis",
    "5cdEh9F2hJL",
    "6s7QHgap2fW",
    "Dd4bFSTQ8gi",
    "XB4GS9ShBRE",
]

HYPOTHESIS = """
T7 candidate_10 suffers 39/81 failures from false-positive stops, 228/265 LLM intrafloor
parse_failed / off-by-one indexing bugs, and split-flight stair landing premature floor
transitions. Upgrading to Qwen2.5-VL-7B with VerifyBeforeStop + 3D RejectedFPRegistry,
fixing DP7/DP8 indexing, and adding the 2.5 m^2 landing-area stair guard (Run A) plus
the unified 3D WaypointGraph + Visual SoM VLM planner (Run B) addresses all three root causes.
"""

MECHANISM = """
Feature-flagged V2_* env vars inside tracks/t9/track9_harness/ delegating to ascent/v2/:
  - V2_FIX_DP7_DP8=1
  - V2_USE_VLM_FOR_LLM=1
  - V2_VERIFY_BEFORE_STOP=1 (r=0.75m)
  - V2_LANDING_STAIR_GUARD=1 (min_area=2.5m^2)
  - V2_USE_WAYPOINT_GRAPH=0|1 (Run A vs Run B)
"""

PREDICTED_CHANGE = "Eliminates majority of false-positive stops and LLM parse failures."
PREDICTED_SR_DELTA = 0.08
WHY_THIS_WILL_WORK = "Directly verified offline on all 39 val_200 false-positive videos."
WHY_ALTERNATIVES_REJECTED = "Threshold tuning cannot distinguish confusers like framed art vs TV or armchair vs couch."
FALSIFIABILITY_CHECK = "Logs show [V2_VERIFY_STOP] REJECT + [V2_FP_MASKED] and parsed_ok=True in telemetry."
