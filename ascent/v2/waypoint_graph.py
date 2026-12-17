"""Unified 3D WaypointGraph (Frontiers U ObjectNodes U Portals) + Visual SoM VLM Planner.

Flag-gated for Run B (`V2_USE_WAYPOINT_GRAPH=1`, retiring Places365 + RAM++):
  - Projects D-FINE COCO bboxes via median depth inside the inner bbox to 3D world coords.
  - Deduplicates same-category ObjectNodes within `dedup_radius_m` (default 0.85m).
  - Snaps nodes to navigable standoff points on `ObstacleMap._navigable_map`.
  - Renders an annotated Bird's-Eye-View (BEV) + egocentric RGB Set-of-Mark (SoM) image.
  - Queries Qwen2.5-VL-7B to select the best next waypoint (1-based JSON Index -> 0-based).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .vlm_client import V2VLMClient, extract_json_object, to_pil_rgb


@dataclass
class WaypointNode:
    node_id: int
    kind: str  # "frontier" | "object" | "portal"
    label: str
    pos_3d: np.ndarray  # (3,) world xyz
    nav_xy: np.ndarray  # (2,) snapped navigable standoff xy
    floor_idx: int = 0
    confidence: float = 1.0
    last_seen_step: int = 0
    seen_count: int = 1
    visited: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)


def project_bbox_median_depth_to_3d(
    bbox_xyxy: np.ndarray,
    depth: np.ndarray,
    tf_camera_to_episodic: np.ndarray,
    min_depth: float,
    max_depth: float,
    fx: float,
    fy: float,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    inner_ratio: float = 0.5,
) -> Optional[np.ndarray]:
    """Back-project a 2D bbox center via median valid depth to 3D episodic coordinates.

    Matches VLFM/ASCENT camera convention: camera +X forward, +Y left, +Z up
    (same as `vlfm.utils.geometry_utils.get_point_cloud`).
    """
    h, w = depth.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.05:
        x1, x2 = x1 * w, x2 * w
        y1, y2 = y1 * h, y2 * h

    ix1, iy1 = max(0, int(round(min(x1, x2)))), max(0, int(round(min(y1, y2))))
    ix2, iy2 = min(w, int(round(max(x1, x2)))), min(h, int(round(max(y1, y2))))
    if ix2 <= ix1 + 2 or iy2 <= iy1 + 2:
        return None

    # Use inner 50% of bbox to avoid background depth bleed
    bw, bh = ix2 - ix1, iy2 - iy1
    mx = int(round(bw * (1.0 - inner_ratio) * 0.5))
    my = int(round(bh * (1.0 - inner_ratio) * 0.5))
    patch = depth[iy1 + my : max(iy1 + my + 1, iy2 - my), ix1 + mx : max(ix1 + mx + 1, ix2 - mx)]
    if patch.ndim == 3:
        patch = patch[:, :, 0]

    # Habitat normalized depth in [0, 1] -> meters
    d_m = patch.astype(np.float64) * (max_depth - min_depth) + min_depth
    valid = d_m[(d_m > min_depth + 0.05) & (d_m < max_depth - 0.05) & np.isfinite(d_m)]
    if valid.size < 5:
        return None

    z_cam = float(np.median(valid))
    u = 0.5 * (ix1 + ix2)
    v = 0.5 * (iy1 + iy2)
    cx_val = (w - 1) * 0.5 if cx is None else float(cx)
    cy_val = (h - 1) * 0.5 if cy is None else float(cy)

    # Camera frame (x forward, y left, z up) matching vlfm get_point_cloud
    x_c = z_cam
    y_c = -((u - cx_val) / float(fx)) * z_cam
    z_c = -((v - cy_val) / float(fy)) * z_cam
    pt_cam = np.array([x_c, y_c, z_c, 1.0], dtype=np.float64)
    pt_world = tf_camera_to_episodic @ pt_cam
    return pt_world[:3]


def snap_to_navigable_standoff(
    target_xy: np.ndarray,
    navigable_map: np.ndarray,
    xy_to_px_fn,
    px_to_xy_fn,
    pixels_per_meter: float,
    robot_xy: Optional[np.ndarray] = None,
    min_standoff_m: float = 0.6,
    max_standoff_m: float = 1.8,
    n_angles: int = 16,
) -> np.ndarray:
    """Snap a 2D world point to the nearest navigable standoff pixel."""
    h, w = navigable_map.shape[:2]
    t_xy = np.asarray(target_xy, dtype=np.float64).reshape(2)
    t_px = xy_to_px_fn(np.atleast_2d(t_xy))[0]
    col, row = int(round(float(t_px[0]))), int(round(float(t_px[1])))

    # If target itself is already navigable and min_standoff_m == 0, accept immediately
    if min_standoff_m <= 0.05 and 0 <= row < h and 0 <= col < w and navigable_map[row, col]:
        return t_xy

    # Prefer angles facing the robot if robot_xy is known
    base_angle = 0.0
    if robot_xy is not None:
        r_px = xy_to_px_fn(np.atleast_2d(robot_xy))[0]
        base_angle = math.atan2(float(r_px[1]) - row, float(r_px[0]) - col)

    angles = [base_angle + (2.0 * math.pi * k / n_angles) for k in range(n_angles)]
    # Order angles symmetrically around base_angle (0, +d, -d, +2d, -2d, ...)
    ordered_angles = [base_angle]
    for k in range(1, n_angles // 2 + 1):
        da = 2.0 * math.pi * k / n_angles
        ordered_angles.append(base_angle + da)
        if k < n_angles - k:
            ordered_angles.append(base_angle - da)

    r_step = 0.25
    r_m = max(0.0, min_standoff_m)
    while r_m <= max_standoff_m + 1e-6:
        r_px = r_m * pixels_per_meter
        for ang in ordered_angles:
            nc = col + int(round(r_px * math.cos(ang)))
            nr = row + int(round(r_px * math.sin(ang)))
            if 0 <= nr < h and 0 <= nc < w and navigable_map[nr, nc]:
                snapped_xy = px_to_xy_fn(np.array([[float(nc), float(nr)]]))[0]
                return np.asarray(snapped_xy, dtype=np.float64).reshape(2)
        r_m += r_step

    return t_xy


class UnifiedWaypointGraph:
    """Unified 3D WaypointGraph = Frontiers U ObjectNodes U Portals."""

    def __init__(
        self,
        dedup_radius_m: float = 0.85,
        object_min_conf: float = 0.45,
        standoff_min_m: float = 0.6,
        standoff_max_m: float = 1.8,
        visit_radius_m: float = 1.0,
    ) -> None:
        self.dedup_radius_m = float(dedup_radius_m)
        self.object_min_conf = float(object_min_conf)
        self.standoff_min_m = float(standoff_min_m)
        self.standoff_max_m = float(standoff_max_m)
        self.visit_radius_m = float(visit_radius_m)

        self._next_id = 1
        self.object_nodes: Dict[int, List[WaypointNode]] = {}  # floor_idx -> nodes
        self.portal_nodes: Dict[int, List[WaypointNode]] = {}
        self.frontier_nodes: Dict[int, List[WaypointNode]] = {}

    def reset(self) -> None:
        self._next_id = 1
        self.object_nodes.clear()
        self.portal_nodes.clear()
        self.frontier_nodes.clear()

    def _alloc_id(self) -> int:
        nid = self._next_id
        self._next_id += 1
        return nid

    def mark_visited_near(self, floor_idx: int, robot_xy: np.ndarray) -> None:
        r_xy = np.asarray(robot_xy, dtype=np.float64).reshape(2)
        for store in (self.object_nodes, self.portal_nodes):
            for n in store.get(floor_idx, []):
                if np.linalg.norm(n.nav_xy - r_xy) <= self.visit_radius_m:
                    n.visited = True

    def update_objects_from_dfine(
        self,
        floor_idx: int,
        coco_detections: Any,
        depth: np.ndarray,
        tf_camera_to_episodic: np.ndarray,
        min_depth: float,
        max_depth: float,
        fx: float,
        fy: float,
        obstacle_map: Any,
        robot_xy: np.ndarray,
        step: int,
    ) -> int:
        """Project D-FINE COCO detections to 3D, deduplicate within 0.85m, snap standoff."""
        if coco_detections is None or not hasattr(coco_detections, "boxes"):
            return 0
        boxes = getattr(coco_detections, "boxes", [])
        logits = getattr(coco_detections, "logits", [])
        phrases = getattr(coco_detections, "phrases", [])
        if len(boxes) == 0:
            return 0

        nodes = self.object_nodes.setdefault(floor_idx, [])
        added_or_updated = 0
        nav_map = obstacle_map._navigable_map
        ppm = float(obstacle_map.pixels_per_meter)

        for idx in range(len(boxes)):
            conf = float(logits[idx]) if idx < len(logits) else 0.0
            if conf < self.object_min_conf:
                continue
            label = str(phrases[idx]).strip().lower() if idx < len(phrases) else "object"
            pos_3d = project_bbox_median_depth_to_3d(
                bbox_xyxy=boxes[idx],
                depth=depth,
                tf_camera_to_episodic=tf_camera_to_episodic,
                min_depth=min_depth,
                max_depth=max_depth,
                fx=fx,
                fy=fy,
            )
            if pos_3d is None:
                continue

            # Deduplicate within dedup_radius_m (0.85m) for same category on this floor
            matched = None
            best_d = self.dedup_radius_m
            for existing in nodes:
                if existing.label != label:
                    continue
                d = float(np.linalg.norm(existing.pos_3d - pos_3d))
                if d <= best_d:
                    best_d = d
                    matched = existing

            if matched is not None:
                alpha = 1.0 / float(matched.seen_count + 1)
                matched.pos_3d = (1.0 - alpha) * matched.pos_3d + alpha * pos_3d
                matched.confidence = max(matched.confidence, conf)
                matched.seen_count += 1
                matched.last_seen_step = step
                matched.nav_xy = snap_to_navigable_standoff(
                    matched.pos_3d[:2],
                    nav_map,
                    obstacle_map._xy_to_px,
                    obstacle_map._px_to_xy,
                    ppm,
                    robot_xy=robot_xy,
                    min_standoff_m=self.standoff_min_m,
                    max_standoff_m=self.standoff_max_m,
                )
            else:
                nav_xy = snap_to_navigable_standoff(
                    pos_3d[:2],
                    nav_map,
                    obstacle_map._xy_to_px,
                    obstacle_map._px_to_xy,
                    ppm,
                    robot_xy=robot_xy,
                    min_standoff_m=self.standoff_min_m,
                    max_standoff_m=self.standoff_max_m,
                )
                nodes.append(
                    WaypointNode(
                        node_id=self._alloc_id(),
                        kind="object",
                        label=label,
                        pos_3d=pos_3d,
                        nav_xy=nav_xy,
                        floor_idx=floor_idx,
                        confidence=conf,
                        last_seen_step=step,
                    )
                )
            added_or_updated += 1
        return added_or_updated

    def update_frontiers_and_portals(
        self,
        floor_idx: int,
        frontiers: np.ndarray,
        obstacle_map: Any,
        robot_xy: np.ndarray,
        step: int,
        disabled_frontiers: Optional[set] = None,
    ) -> None:
        nav_map = obstacle_map._navigable_map
        ppm = float(obstacle_map.pixels_per_meter)
        disabled = disabled_frontiers or set()

        f_nodes: List[WaypointNode] = []
        if frontiers is not None and len(frontiers) > 0:
            for pt in frontiers:
                pt_arr = np.asarray(pt, dtype=np.float64).reshape(-1)
                if pt_arr.size < 2:
                    continue
                if tuple(pt_arr[:2]) in disabled:
                    continue
                nav_xy = snap_to_navigable_standoff(
                    pt_arr[:2],
                    nav_map,
                    obstacle_map._xy_to_px,
                    obstacle_map._px_to_xy,
                    ppm,
                    robot_xy=robot_xy,
                    min_standoff_m=0.0,
                    max_standoff_m=1.2,
                )
                f_nodes.append(
                    WaypointNode(
                        node_id=self._alloc_id(),
                        kind="frontier",
                        label="unexplored_frontier",
                        pos_3d=np.array([pt_arr[0], pt_arr[1], 0.0]),
                        nav_xy=nav_xy,
                        floor_idx=floor_idx,
                        last_seen_step=step,
                        meta={"raw_frontier": pt_arr[:2].copy()},
                    )
                )
        self.frontier_nodes[floor_idx] = f_nodes

        p_nodes: List[WaypointNode] = []
        for direction, attr_has, attr_f, attr_exp in (
            ("upstairs_portal", "_has_up_stair", "_up_stair_frontiers", "_explored_up_stair"),
            ("downstairs_portal", "_has_down_stair", "_down_stair_frontiers", "_explored_down_stair"),
        ):
            if getattr(obstacle_map, attr_has, False) and not getattr(obstacle_map, attr_exp, False):
                sf = getattr(obstacle_map, attr_f, np.array([]))
                if sf is not None and np.asarray(sf).size >= 2:
                    pt = np.asarray(sf).reshape(-1, 2)[0]
                    nav_xy = snap_to_navigable_standoff(
                        pt,
                        nav_map,
                        obstacle_map._xy_to_px,
                        obstacle_map._px_to_xy,
                        ppm,
                        robot_xy=robot_xy,
                        min_standoff_m=0.0,
                        max_standoff_m=2.0,
                    )
                    p_nodes.append(
                        WaypointNode(
                            node_id=self._alloc_id(),
                            kind="portal",
                            label=direction,
                            pos_3d=np.array([pt[0], pt[1], 0.0]),
                            nav_xy=nav_xy,
                            floor_idx=floor_idx,
                            last_seen_step=step,
                            meta={"direction": "up" if "up" in direction else "down"},
                        )
                    )
        self.portal_nodes[floor_idx] = p_nodes

    def get_candidate_nodes(
        self,
        floor_idx: int,
        robot_xy: np.ndarray,
        max_nodes: int = 12,
    ) -> List[WaypointNode]:
        """Collect unified candidates: Frontiers U unvisited ObjectNodes U Portals."""
        r_xy = np.asarray(robot_xy, dtype=np.float64).reshape(2)
        frontiers = list(self.frontier_nodes.get(floor_idx, []))
        objects = [n for n in self.object_nodes.get(floor_idx, []) if not n.visited]
        portals = list(self.portal_nodes.get(floor_idx, []))

        # Prefer meaningful frontiers >= 1.2m away if available (avoids re-picking immediate point)
        far_frontiers = [n for n in frontiers if float(np.linalg.norm(n.nav_xy - r_xy)) >= 1.2]
        if far_frontiers:
            frontiers = far_frontiers
        frontiers.sort(key=lambda n: float(np.linalg.norm(n.nav_xy - r_xy)))
        objects.sort(key=lambda n: (-n.confidence, float(np.linalg.norm(n.nav_xy - r_xy))))

        selected: List[WaypointNode] = []
        selected.extend(portals[:2])
        selected.extend(frontiers[: max(1, max_nodes // 2)])
        remaining = max_nodes - len(selected)
        if remaining > 0:
            selected.extend(objects[:remaining])
        return selected[:max_nodes]


class VisualSoMPlanner:
    """Visual Set-of-Mark VLM planner over UnifiedWaypointGraph (BEV + RGB views)."""

    KIND_COLORS_RGB = {
        "frontier": (0, 180, 220),
        "object": (245, 130, 20),
        "portal": (190, 40, 210),
    }

    def __init__(
        self,
        vlm_client: Optional[V2VLMClient] = None,
        base_url: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        timeout: float = 30.0,
    ) -> None:
        self.vlm = vlm_client or V2VLMClient(base_url=base_url, model=model, timeout=timeout)

    def render_annotated_bev(
        self,
        obstacle_map: Any,
        robot_xy: np.ndarray,
        robot_heading: float,
        candidates: List[WaypointNode],
        out_size: int = 512,
    ) -> Image.Image:
        """Render tight-cropped BEV with numbered Set-of-Mark badges [1..K]."""
        explored = obstacle_map.explored_area.astype(bool)
        navigable = obstacle_map._navigable_map.astype(bool)
        obstacles = obstacle_map._map.astype(bool)

        h, w = explored.shape[:2]
        canvas = np.full((h, w, 3), 245, dtype=np.uint8)
        canvas[explored] = (210, 232, 245)
        canvas[navigable] = (235, 248, 235)
        canvas[obstacles] = (45, 45, 55)

        r_px = obstacle_map._xy_to_px(np.atleast_2d(robot_xy))[0]
        rc, rr = int(round(float(r_px[0]))), int(round(float(r_px[1])))

        ys, xs = np.where(explored | obstacles | navigable)
        if ys.size > 0:
            pad = 40
            y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad)
            x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad)
        else:
            y0, y1 = max(0, rr - 150), min(h, rr + 150)
            x0, x1 = max(0, rc - 150), min(w, rc + 150)

        crop = canvas[y0:y1, x0:x1]
        ch, cw = max(1, crop.shape[0]), max(1, crop.shape[1])
        scale = out_size / float(max(ch, cw))
        rw, rh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
        bev_resized = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_NEAREST)

        bev_pil = Image.fromarray(bev_resized)
        draw = ImageDraw.Draw(bev_pil)

        def map_pt(px_xy: np.ndarray) -> Tuple[int, int]:
            mx = int(round((float(px_xy[0]) - x0) * scale))
            my = int(round((float(px_xy[1]) - y0) * scale))
            return max(6, min(rw - 7, mx)), max(6, min(rh - 7, my))

        # Draw robot marker + heading arrow
        rx, ry = map_pt(r_px)
        draw.ellipse([rx - 7, ry - 7, rx + 7, ry + 7], fill=(20, 90, 255), outline=(255, 255, 255))
        hx = int(round(rx + 18 * math.cos(robot_heading)))
        hy = int(round(ry - 18 * math.sin(robot_heading)))
        draw.line([(rx, ry), (hx, hy)], fill=(20, 90, 255), width=3)

        # Draw 1-based Set-of-Mark badges [1..K]
        for idx, node in enumerate(candidates, start=1):
            npx = obstacle_map._xy_to_px(np.atleast_2d(node.nav_xy))[0]
            nx, ny = map_pt(npx)
            color = self.KIND_COLORS_RGB.get(node.kind, (100, 100, 100))
            r_badge = 11
            draw.ellipse(
                [nx - r_badge, ny - r_badge, nx + r_badge, ny + r_badge],
                fill=color,
                outline=(0, 0, 0),
            )
            label = str(idx)
            tx = nx - (6 if len(label) > 1 else 3)
            draw.text((tx, ny - 6), label, fill=(255, 255, 255))

        return bev_pil

    def select_waypoint(
        self,
        target_object: str,
        obstacle_map: Any,
        robot_xy: np.ndarray,
        robot_heading: float,
        candidates: List[WaypointNode],
        current_rgb: Optional[np.ndarray] = None,
        extra_rgb_views: Optional[List[np.ndarray]] = None,
    ) -> Tuple[int, str, str]:
        """Select best waypoint index (0-based) using Qwen2.5-VL-7B over BEV + RGB SoM.

        Returns (chosen_0based_idx, reason, raw_response).
        """
        if not candidates:
            return 0, "no_candidates", ""
        if len(candidates) == 1:
            return 0, "single_candidate", '{"Index": 1, "Reason": "only candidate"}'

        bev_img = self.render_annotated_bev(obstacle_map, robot_xy, robot_heading, candidates)
        images: List[Any] = [bev_img]
        if current_rgb is not None:
            images.append(to_pil_rgb(current_rgb))
        if extra_rgb_views:
            for view in extra_rgb_views[:2]:
                images.append(to_pil_rgb(view))

        r_xy = np.asarray(robot_xy, dtype=np.float64).reshape(2)
        node_lines = []
        for idx, n in enumerate(candidates, start=1):
            dist = float(np.linalg.norm(n.nav_xy - r_xy))
            extra = f", conf={n.confidence:.2f}" if n.kind == "object" else ""
            node_lines.append(f"  [{idx}] kind={n.kind} label={n.label} dist={dist:.1f}m{extra}")

        prompt = (
            f"You are an indoor visual navigation planner looking for a '{target_object}'.\n"
            "Image 1 is the top-down Bird's-Eye-View map (blue dot+arrow = robot; "
            "cyan = Frontier, orange = ObjectNode, magenta = Stair Portal) with 1-based numbered markers.\n"
            "Following image(s) show the robot's current camera view(s).\n\n"
            "Candidate waypoints:\n"
            + "\n".join(node_lines)
            + "\n\n"
            f"Choose the single best waypoint (1 to {len(candidates)}) most likely to lead quickly to a '{target_object}'. "
            "Prefer unexplored frontiers leading into plausible rooms, object anchors co-occurring with the target, "
            "or stair portals if the current floor is mostly explored.\n"
            'Respond ONLY in valid JSON: {"Index": <integer 1..K>, "Reason": "<brief reason>"}'
        )

        raw = self.vlm.chat(
            prompt=prompt,
            system_prompt="You are a concise spatial navigation planner. Output strict JSON only.",
            images=images,
            temperature=0.0,
            max_tokens=128,
            max_image_side=1024,
        )

        data = extract_json_object(raw)
        if data is not None and "Index" in data:
            try:
                idx_1 = int(data["Index"])
                if 1 <= idx_1 <= len(candidates):
                    return idx_1 - 1, str(data.get("Reason", "")), raw
                if idx_1 == 0:
                    return 0, str(data.get("Reason", "")), raw
            except Exception:
                pass
        return 0, "parse_failed", raw
