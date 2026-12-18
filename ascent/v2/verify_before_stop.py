"""VerifyBeforeStop + 3D RejectedFPRegistry (r=0.75m).

Builds a side-by-side full-room RGB (with red bounding box when available) +
padded zoomed crop, queries Qwen2.5-VL-7B with category-specific contrastive
rules, and on REJECT masks out a 3D sphere of radius 0.75m so the agent resumes
exploring without re-stopping on the same false positive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .vlm_client import V2VLMClient, extract_json_object, to_pil_rgb


# Category-specific contrastive verification rules targeting known HM3D FPs.
CONTRASTIVE_RULES: Dict[str, str] = {
    "bed": (
        "TARGET = BED. Accept ONLY if there is an actual bed for sleeping (visible mattress, "
        "bed frame/headboard, bedding/blanket/duvet, and/or sleeping pillows). "
        "REJECT if it is a couch/sofa, sectional, ottoman, bench, kitchen counter/island, "
        "table, cabinet/dresser, door or doorway, dog crate/kennel, crib/playpen, rug, or wall."
    ),
    "tv": (
        "TARGET = TV (television or monitor). Accept ONLY if there is an actual electronic "
        "television or display screen (distinct rectangular dark/lit display panel with TV bezel, "
        "stand, media console setup, or wall-mounted screen hardware). "
        "REJECT if it is framed wall art, painting, poster, photograph, mirror, dark cabinet, "
        "refrigerator/microwave/oven, dark doorway/hallway opening, window, headboard, fireplace, "
        "or dark furniture/desk."
    ),
    "couch": (
        "TARGET = COUCH (sofa). Accept ONLY if it is a multi-seat upholstered sofa/couch wide "
        "enough for 2 or more people (continuous multi-seat cushion or sectional sofa with backrest). "
        "REJECT if it is a single-person armchair, accent chair, recliner, office/desk chair, "
        "dining chair, bed, ottoman, bench, cabinet, or table."
    ),
    "sofa": (
        "TARGET = COUCH (sofa). Accept ONLY if it is a multi-seat upholstered sofa/couch wide "
        "enough for 2 or more people. REJECT single armchairs, accent chairs, dining/desk chairs, "
        "beds, ottomans, or benches."
    ),
    "potted_plant": (
        "TARGET = POTTED PLANT. Accept ONLY if there is an actual plant with visible leaves, stems, "
        "foliage, or flowers growing in a pot, planter, or vase. "
        "REJECT if it is an empty bowl/dish/basket on a dresser or table, decorative centerpiece "
        "without foliage, lamp, trash can, towel, pillow, or framed artwork."
    ),
    "plant": (
        "TARGET = POTTED PLANT. Accept ONLY if there is an actual plant with visible leaves, stems, "
        "foliage, or flowers in a pot/planter. REJECT empty bowls on dressers/tables, lamps, "
        "decorative bowls, trash cans, or wall decor."
    ),
    "chair": (
        "TARGET = CHAIR. Accept ONLY if there is a single-seat chair (armchair, dining chair, "
        "desk/office chair, recliner, or stool with seat). "
        "REJECT if it is a multi-seat couch/sofa, bed, table, cabinet, lamp, toilet, or clutter."
    ),
    "toilet": (
        "TARGET = TOILET. Accept ONLY if there is an actual porcelain bathroom toilet (toilet bowl "
        "with seat/lid and flush tank/wall-mount plumbing). "
        "REJECT if it is a bathroom sink/vanity, bathtub, trash can, laundry hamper, chair, or stool."
    ),
}


def normalize_category(raw_category: str) -> str:
    cat = raw_category.split("|")[0].strip().lower().replace(" ", "_")
    aliases = {
        "tv_monitor": "tv",
        "television": "tv",
        "monitor": "tv",
        "sofa": "couch",
        "potted plant": "potted_plant",
        "plant": "potted_plant",
    }
    return aliases.get(cat, cat)


def get_contrastive_rule(category: str) -> str:
    norm = normalize_category(category)
    if norm in CONTRASTIVE_RULES:
        return CONTRASTIVE_RULES[norm]
    return (
        f"TARGET = {norm.upper()}. Accept ONLY if the candidate object is clearly and unambiguously "
        f"a real {norm}. REJECT visually similar furniture, fixtures, doorways, wall art, or clutter."
    )


@dataclass
class RejectedEntry:
    pos_xyz: np.ndarray  # shape (3,)
    radius_m: float
    category: str
    step: int
    reason: str


class RejectedFPRegistry:
    """Per-env 3D spatial registry of VLM-rejected false-positive spheres (default r=0.75m)."""

    def __init__(self, radius_m: float = 0.75) -> None:
        self.radius_m = float(radius_m)
        self._entries: Dict[int, List[RejectedEntry]] = {}

    def reset(self, env: Optional[int] = None) -> None:
        if env is None:
            self._entries.clear()
        else:
            self._entries[env] = []

    def count(self, env: int) -> int:
        return len(self._entries.get(env, []))

    @staticmethod
    def _to_xyz(pos: np.ndarray) -> np.ndarray:
        arr = np.asarray(pos, dtype=np.float64).reshape(-1)
        if arr.size >= 3:
            return arr[:3].copy()
        if arr.size == 2:
            return np.array([arr[0], arr[1], 0.0], dtype=np.float64)
        raise ValueError(f"Expected 2D or 3D position, got shape {arr.shape}")

    def add(
        self,
        env: int,
        pos: np.ndarray,
        category: str,
        step: int = 0,
        reason: str = "",
        radius_m: Optional[float] = None,
    ) -> RejectedEntry:
        entry = RejectedEntry(
            pos_xyz=self._to_xyz(pos),
            radius_m=float(radius_m if radius_m is not None else self.radius_m),
            category=normalize_category(category),
            step=int(step),
            reason=reason,
        )
        self._entries.setdefault(env, []).append(entry)
        return entry

    def is_rejected(
        self,
        env: int,
        pos: np.ndarray,
        category: Optional[str] = None,
        use_2d_fallback: bool = True,
    ) -> bool:
        entries = self._entries.get(env)
        if not entries:
            return False
        raw = np.asarray(pos, dtype=np.float64).reshape(-1)
        norm_cat = normalize_category(category) if category else None
        for e in entries:
            if norm_cat is not None and e.category != norm_cat:
                continue
            if raw.size >= 3 and not (use_2d_fallback and e.pos_xyz[2] == 0.0 and raw[2] != 0.0):
                dist = float(np.linalg.norm(raw[:3] - e.pos_xyz))
            else:
                dist = float(np.linalg.norm(raw[:2] - e.pos_xyz[:2]))
            if dist <= e.radius_m:
                return True
        return False

    def mask_point_cloud(
        self,
        env: int,
        cloud: np.ndarray,
        category: Optional[str] = None,
    ) -> np.ndarray:
        """Return boolean keep-mask for an (N, >=2) point cloud (True = NOT rejected)."""
        if cloud is None or len(cloud) == 0:
            return np.zeros((0,), dtype=bool)
        entries = self._entries.get(env)
        if not entries:
            return np.ones((len(cloud),), dtype=bool)

        keep = np.ones((len(cloud),), dtype=bool)
        norm_cat = normalize_category(category) if category else None
        has_z = cloud.shape[1] >= 3
        for e in entries:
            if norm_cat is not None and e.category != norm_cat:
                continue
            if has_z and e.pos_xyz[2] != 0.0:
                dists = np.linalg.norm(cloud[:, :3] - e.pos_xyz[None, :3], axis=1)
            else:
                dists = np.linalg.norm(cloud[:, :2] - e.pos_xyz[None, :2], axis=1)
            keep &= dists > e.radius_m
        return keep

    def mask_object_map(
        self,
        env: int,
        obj_map: Any,
        pos: np.ndarray,
        category: str,
        target_key: Optional[str] = None,
        radius_m: Optional[float] = None,
    ) -> int:
        """Mask out the rejected 3D sphere on ASCENT's ObjectPointCloudMap."""
        r = float(radius_m if radius_m is not None else self.radius_m)
        xyz = self._to_xyz(pos)
        removed_pts = 0

        # 1. Disable 2D circular disc on _disabled_object_map and clear _map
        if hasattr(obj_map, "_xy_to_px") and hasattr(obj_map, "_disabled_object_map"):
            px = obj_map._xy_to_px(np.atleast_2d(xyz[:2]))[0]
            cx, cy = int(round(float(px[0]))), int(round(float(px[1])))
            ppm = float(getattr(obj_map, "pixels_per_meter", 20))
            r_px = max(1, int(np.ceil(r * ppm)))
            h, w = obj_map._disabled_object_map.shape[:2]
            y0, y1 = max(0, cy - r_px), min(h, cy + r_px + 1)
            x0, x1 = max(0, cx - r_px), min(w, cx + r_px + 1)
            if y1 > y0 and x1 > x0:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= r_px ** 2
                obj_map._disabled_object_map[y0:y1, x0:x1][disc] = True
                if hasattr(obj_map, "_map"):
                    obj_map._map[y0:y1, x0:x1][disc] = False

        # 2. Strip rejected 3D points from obj_map.clouds
        if hasattr(obj_map, "clouds") and isinstance(obj_map.clouds, dict):
            keys = [target_key] if (target_key and target_key in obj_map.clouds) else list(obj_map.clouds.keys())
            for k in keys:
                pts = obj_map.clouds.get(k)
                if pts is None or len(pts) == 0:
                    continue
                keep = self.mask_point_cloud(env, pts, category=category)
                removed_pts += int(len(pts) - int(np.sum(keep)))
                if np.any(keep):
                    obj_map.clouds[k] = pts[keep]
                else:
                    del obj_map.clouds[k]
            if target_key and target_key not in obj_map.clouds:
                obj_map.last_target_coord = None

        return removed_pts


@dataclass
class VerifyResult:
    verdict: str  # "ACCEPT" or "REJECT"
    accepted: bool
    confidence: float
    what_it_actually_is: str
    reason: str
    raw_response: str
    parse_ok: bool


class VerifyBeforeStop:
    """Side-by-side full-room + zoomed-crop VLM verifier with contrastive rules."""

    def __init__(
        self,
        vlm_client: Optional[V2VLMClient] = None,
        base_url: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        timeout: float = 30.0,
        pad_ratio: float = 0.25,
    ) -> None:
        self.vlm = vlm_client or V2VLMClient(base_url=base_url, model=model, timeout=timeout)
        self.pad_ratio = pad_ratio

    @staticmethod
    def _denorm_bbox(
        bbox: Tuple[float, float, float, float], width: int, height: int
    ) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = [float(v) for v in bbox]
        # Auto-detect normalized [0, 1] coordinates
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.05:
            x1, x2 = x1 * width, x2 * width
            y1, y2 = y1 * height, y2 * height
        ix1 = max(0, min(width - 1, int(round(min(x1, x2)))))
        iy1 = max(0, min(height - 1, int(round(min(y1, y2)))))
        ix2 = max(ix1 + 1, min(width, int(round(max(x1, x2)))))
        iy2 = max(iy1 + 1, min(height, int(round(max(y1, y2)))))
        return ix1, iy1, ix2, iy2

    def build_side_by_side(
        self,
        rgb: Any,
        bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> Tuple[Image.Image, bool]:
        """Compose side-by-side [Full-Room RGB (w/ red bbox) | Padded Crop].

        Returns (composite_pil, has_explicit_bbox).
        """
        full_img = to_pil_rgb(rgb)
        w, h = full_img.size
        left = full_img.copy()

        if bbox is not None:
            x1, y1, x2, y2 = self._denorm_bbox(bbox, w, h)
            draw = ImageDraw.Draw(left)
            for t in range(3):
                draw.rectangle(
                    [max(0, x1 - t), max(0, y1 - t), min(w - 1, x2 + t), min(h - 1, y2 + t)],
                    outline=(255, 0, 0),
                )
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            px = max(16, int(round(bw * self.pad_ratio)))
            py = max(16, int(round(bh * self.pad_ratio)))
            cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
            cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
            crop = full_img.crop((cx1, cy1, cx2, cy2))
            has_bbox = True
        else:
            # Offline / no-bbox mode: foreground-centered zoomed crop (no misleading fake box)
            cx1, cy1 = int(round(w * 0.15)), int(round(h * 0.15))
            cx2, cy2 = int(round(w * 0.85)), int(round(h * 0.90))
            crop = full_img.crop((cx1, cy1, cx2, cy2))
            has_bbox = False

        # Fit crop cleanly to match left panel height while preserving aspect ratio
        resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        cw, ch = crop.size
        scale = min(w / float(max(1, cw)), h / float(max(1, ch)))
        rw = max(1, int(round(cw * scale)))
        rh = max(1, int(round(ch * scale)))
        crop_resized = crop.resize((rw, rh), resample)

        right = Image.new("RGB", (w, h), (20, 20, 20))
        right.paste(crop_resized, ((w - rw) // 2, (h - rh) // 2))

        header_h = 28
        gap = 8
        canvas = Image.new("RGB", (w * 2 + gap, h + header_h), (245, 245, 245))
        canvas.paste(left, (0, header_h))
        canvas.paste(right, (w + gap, header_h))

        draw_c = ImageDraw.Draw(canvas)
        left_label = "LEFT: Full Room (Red Box = Candidate)" if has_bbox else "LEFT: Full Room View"
        right_label = "RIGHT: Padded Candidate Crop" if has_bbox else "RIGHT: Foreground Close-Up"
        draw_c.text((8, 6), left_label, fill=(180, 0, 0) if has_bbox else (20, 20, 20))
        draw_c.text((w + gap + 8, 6), right_label, fill=(20, 20, 20))
        return canvas, has_bbox

    def build_prompt(self, target_category: str, has_bbox: bool) -> str:
        norm_cat = normalize_category(target_category)
        rule = get_contrastive_rule(norm_cat)
        focus_clause = (
            "The LEFT panel shows the full room with a RED bounding box around the candidate detection, "
            "and the RIGHT panel shows a padded close-up crop of that candidate."
            if has_bbox
            else (
                "The robot has navigated close to a candidate object directly ahead and is about to call STOP. "
                "The LEFT panel shows the robot's full-room egocentric RGB view, and the RIGHT panel shows a "
                "close-up of the central foreground."
            )
        )
        return (
            "You are a strict visual stop-verification judge for an indoor mobile robot.\n"
            f"{focus_clause}\n\n"
            f"CONTRASTIVE VERIFICATION RULE:\n{rule}\n\n"
            "Instructions:\n"
            "1. First identify what the main boxed/foreground object actually is.\n"
            f"2. Decide whether it satisfies the rule for '{norm_cat}'.\n"
            "3. Note that 3D-scanned indoor meshes can look slightly noisy, partially occluded, or have "
            "slipcovers/blankets/throws: ACCEPT if the object reasonably matches the target category, "
            "and REJECT if it clearly belongs to a different object category or matches any listed REJECT confuser.\n\n"
            "Respond ONLY with valid JSON:\n"
            '{"verdict": "ACCEPT" or "REJECT", '
            '"what_it_actually_is": "<short object name>", '
            '"confidence": <float 0.0-1.0>, '
            '"reason": "<brief contrastive justification>"}'
        )

    def verify(
        self,
        rgb: Any,
        target_category: str,
        bbox: Optional[Tuple[float, float, float, float]] = None,
        extra_images: Optional[List[Any]] = None,
    ) -> VerifyResult:
        composite, has_bbox = self.build_side_by_side(rgb, bbox=bbox)
        prompt = self.build_prompt(target_category, has_bbox=has_bbox)
        imgs: List[Any] = [composite]
        if extra_images:
            imgs.extend(extra_images)

        raw = self.vlm.chat(
            prompt=prompt,
            system_prompt="You are a precise robot vision verifier. Always output strict JSON only.",
            images=imgs,
            temperature=0.0,
            max_tokens=192,
            max_image_side=1280,
        )

        if raw == "-1":
            # Fail-open on VLM transport failure so episodes don't stall on outage
            return VerifyResult(
                verdict="ACCEPT",
                accepted=True,
                confidence=0.0,
                what_it_actually_is="vlm_error",
                reason="vlm_unreachable_fail_open",
                raw_response=raw,
                parse_ok=False,
            )

        data = extract_json_object(raw)
        if data is not None and "verdict" in data:
            v = str(data.get("verdict", "")).strip().upper()
            if "REJECT" in v:
                verdict = "REJECT"
            elif "ACCEPT" in v:
                verdict = "ACCEPT"
            else:
                verdict = "REJECT"
            try:
                conf = float(data.get("confidence", 0.5))
            except Exception:
                conf = 0.5
            return VerifyResult(
                verdict=verdict,
                accepted=(verdict == "ACCEPT"),
                confidence=conf,
                what_it_actually_is=str(data.get("what_it_actually_is", "")),
                reason=str(data.get("reason", "")),
                raw_response=raw,
                parse_ok=True,
            )

        upper = raw.upper()
        if "REJECT" in upper and "ACCEPT" not in upper:
            return VerifyResult("REJECT", False, 0.5, "", "parsed_from_text", raw, False)
        if "ACCEPT" in upper and "REJECT" not in upper:
            return VerifyResult("ACCEPT", True, 0.5, "", "parsed_from_text", raw, False)
        return VerifyResult("REJECT", False, 0.0, "", "parse_failed_conservative_reject", raw, False)
