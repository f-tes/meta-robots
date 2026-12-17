"""
dps.py — Decision Points DP1–DP12 for Track9Harness.

Fixes DP7/DP8 off-by-one bug:
  - Prompts explicitly number areas 1..K and floors 1..N (matching ASCENT llm_planner.py).
  - parse_intrafloor_response converts 1-based JSON "Index" (1..K) -> 0-based (idx - 1).
  - parse_interfloor_response validates 1-based JSON "Index" (1..total_floors) matching
    llm_planner.py's 1-based `current_floor = cur_floor_index[env] + 1`.
"""

import json
import re
import numpy as np

from ascent.v2.config import get_v2_config
from ascent.v2.vlm_client import extract_json_object


def _extract_index_and_reason(response: str):
    """Parse JSON (or regex fallback) for Index and Reason."""
    if not response or response == "-1":
        return None, "empty_or_timeout"

    data = extract_json_object(response)
    if data is not None:
        for key in ("Index", "index", "area_index", "floor_index"):
            if key in data:
                try:
                    return int(data[key]), str(data.get("Reason", data.get("reason", "")))
                except Exception:
                    pass

    m = re.search(r'"?(?:Index|index|Area\s+Index|Floor\s+Index)"?\s*[:=]\s*(\d+)', response)
    if m:
        reason_m = re.search(r'"?(?:Reason|reason)"?\s*[:=]\s*"([^"]*)"', response)
        return int(m.group(1)), (reason_m.group(1) if reason_m else "")
    return None, "parse_failed"


class DPMixin:

    def compute_frontier_value(self, mss: float, distance: float) -> float:
        """DP1: Score a frontier. Baseline: mss + exp(-d) if d<=3m else mss."""
        return mss + np.exp(-distance) if distance <= 3.0 else mss

    def should_trigger_llm(
        self,
        sorted_values: list,
        distances: list,
        num_frontiers: int,
    ) -> bool:
        """DP2: Gate LLM call. Baseline: all frontiers >3m AND >=3 frontiers."""
        return all(d > 3.0 for d in distances) and num_frontiers >= 3

    def should_trigger_multifloor_llm(
        self,
        floor_num: int,
        steps_since_last_ask: int,
        floor_exp_steps: int,
        use_multi_floor: bool,
    ) -> bool:
        """DP3: Gate inter-floor LLM. Baseline: floor>1 AND steps>=60 AND use_multi_floor."""
        return floor_num > 1 and steps_since_last_ask >= 60 and use_multi_floor

    def filter_diverse_frontiers(self, candidates: list, topk: int) -> list:
        """DP4: Deduplicate frontiers by visual similarity. Baseline: SSIM threshold 0.75."""
        from skimage.metrics import structural_similarity as ssim
        selected = []
        selected_imgs = []
        for idx, img, step in candidates:
            if not selected_imgs or all(
                ssim(img, s, data_range=1.0) < 0.75 for s in selected_imgs
            ):
                selected.append((idx, step))
                selected_imgs.append(img)
            if len(selected) >= topk:
                break
        return selected

    def build_intrafloor_prompt(
        self,
        target_object: str,
        area_descriptions: list,
        room_probabilities: dict,
    ) -> str:
        """DP5: Build single-floor LLM prompt with explicit 1-based Area 1..K numbering."""
        k = len(area_descriptions)
        areas = "\n".join(
            f"Area {i + 1}: room={desc.get('room', 'unknown')}, "
            f"objects={desc.get('objects', 'none')} "
            f"(room probability: {room_probabilities.get(desc.get('room', ''), 0.0):.1f}%)"
            for i, desc in enumerate(area_descriptions)
        )
        return (
            f"You are a navigation assistant. The robot is looking for a {target_object}.\n"
            f"The following {k} areas are visible (numbered 1 to {k}):\n{areas}\n"
            f"Which area (1 to {k}) is most likely to contain a {target_object}? "
            f'Respond ONLY in valid JSON: {{"Index": <integer 1..{k}>, "Reason": "<brief reason>"}}'
        )

    def build_interfloor_prompt(
        self,
        target_object: str,
        current_floor: int,
        total_floors: int,
        floor_probs: list,
        room_probs: list,
        floor_descriptions: list,
    ) -> str:
        """DP6: Build multi-floor LLM prompt with explicit 1-based Floor 1..N numbering."""
        lines = []
        for i, desc in enumerate(floor_descriptions):
            fl_id = i + 1
            if isinstance(floor_probs, dict):
                prob = float(floor_probs.get(fl_id, 0.0))
            elif i < len(floor_probs):
                prob = float(floor_probs[i])
            else:
                prob = 0.0
            lines.append(f"Floor {fl_id}: {desc} (floor probability: {prob:.2f})")
        floors = "\n".join(lines)
        return (
            f"You are a navigation assistant. The robot is on Floor {current_floor} "
            f"of {total_floors}, looking for a {target_object}.\n"
            f"Floor summaries (numbered 1 to {total_floors}):\n{floors}\n"
            f"Which floor (1 to {total_floors}) is most likely to contain a {target_object}? "
            f'Respond ONLY in valid JSON: {{"Index": <integer 1..{total_floors}>, "Reason": "<brief reason>"}}'
        )

    def parse_intrafloor_response(self, response: str, num_candidates: int) -> tuple:
        """DP7: Parse LLM JSON -> (0-based area_index, reason).

        When V2_FIX_DP7_DP8=1 (default): converts 1-based JSON "Index" (1..K) to
        0-based (idx - 1), fixing the off-by-one bug where K returned parse_failed
        and 1..K-1 selected the wrong frontier.
        """
        cfg = get_v2_config()
        idx, reason = _extract_index_and_reason(response)
        if idx is None or num_candidates <= 0:
            return 0, "parse_failed"

        if cfg.fix_dp7_dp8:
            if 1 <= idx <= num_candidates:
                return idx - 1, reason
            if idx == 0:
                return 0, reason or "zero_indexed_fallback"
            return 0, "parse_failed"

        # Legacy behavior when flag disabled
        if 0 <= idx < num_candidates:
            return idx, reason
        return 0, "parse_failed"

    def parse_interfloor_response(
        self, response: str, current_floor: int, total_floors: int
    ) -> tuple:
        """DP8: Parse floor selection -> (1-based floor_index matching llm_planner.py, reason)."""
        cfg = get_v2_config()
        idx, reason = _extract_index_and_reason(response)
        if idx is None or total_floors <= 0:
            return current_floor, "parse_failed"

        if cfg.fix_dp7_dp8:
            # llm_planner.py compares target_floor against 1-based current_floor = cur_floor_index + 1
            if 1 <= idx <= total_floors:
                return idx, reason
            if idx == 0:
                return 1, reason or "zero_indexed_floor_fallback"
            return current_floor, "parse_failed"

        if 0 <= idx < total_floors:
            return idx, reason
        return current_floor, "parse_failed"

    def select_stair_waypoint(
        self,
        robot_xy: np.ndarray,
        heading: float,
        depth_map: np.ndarray,
        camera_fov: float,
        cx: float,
        stair_end_px: np.ndarray,
        last_carrot_xy: np.ndarray,
        last_carrot_px: np.ndarray,
        pixels_per_meter: float,
        disable_end: bool,
        xy_to_px_fn,
    ) -> np.ndarray:
        """DP9: Choose stair waypoint (preserved from T7 candidate_10: 0.4m carrot)."""
        direction = np.array([np.cos(heading), np.sin(heading)])
        if disable_end:
            return robot_xy + 1.5 * direction
        BASELINE_M = 0.8
        PULLBACK_M = min(0.5, BASELINE_M / 2.0)  # 0.4m
        distance = BASELINE_M - PULLBACK_M
        candidate_xy = robot_xy + distance * direction
        try:
            l1_last = (
                np.abs(stair_end_px[0] - last_carrot_px[0][0])
                + np.abs(stair_end_px[1] - last_carrot_px[0][1])
            )
            l1_candidate = (
                np.abs(stair_end_px[0] - xy_to_px_fn(candidate_xy)[0])
                + np.abs(stair_end_px[1] - xy_to_px_fn(candidate_xy)[1])
            )
            return candidate_xy if l1_last > l1_candidate else last_carrot_xy
        except (IndexError, TypeError):
            return candidate_xy

    def get_value_map_fusion_type(self) -> str:
        """DP10: Value map fusion. Baseline: 'default'."""
        return "default"

    def update_value_map(
        self,
        curr_conf: np.ndarray,
        new_conf: np.ndarray,
        curr_vals: np.ndarray,
        new_vals: np.ndarray,
        use_max_confidence: bool,
    ) -> tuple:
        """DP11: Confidence-weighted value map update."""
        total_conf = curr_conf + new_conf
        safe = total_conf > 0
        new_conf_map = np.where(safe, total_conf, curr_conf)
        safe_3d = safe[..., np.newaxis]
        total_3d = total_conf[..., np.newaxis]
        curr_c = curr_conf[..., np.newaxis]
        new_c = new_conf[..., np.newaxis]
        new_val_map = np.where(
            safe_3d,
            (curr_c * curr_vals + new_c * new_vals) / total_3d,
            curr_vals,
        )
        return new_conf_map, new_val_map

    def should_attempt_floor_switch(self, floor_steps: int) -> bool:
        """DP12: When to try switching floors. Baseline: floor_steps >= 50."""
        return floor_steps >= 50
