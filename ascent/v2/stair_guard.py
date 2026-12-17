"""Landing-area stair guard for split-flight stair landings.

Blocks `climb_stair_success = True` when the local BFS navigable floor area
around the robot is smaller than `min_area_m2` (default 2.5 m²), preventing
premature floor transitions on intermediate split-flight stair landings.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Optional, Tuple

import numpy as np


class LandingAreaStairGuard:
    """Computes local BFS navigable floor area around robot_px (excluding stair mask)."""

    def __init__(
        self,
        min_area_m2: float = 2.5,
        seed_search_radius_m: float = 0.45,
        max_bfs_radius_m: float = 4.0,
    ) -> None:
        self.min_area_m2 = float(min_area_m2)
        self.seed_search_radius_m = float(seed_search_radius_m)
        self.max_bfs_radius_m = float(max_bfs_radius_m)

    def _find_seed(
        self,
        col: int,
        row: int,
        free_floor: np.ndarray,
        pixels_per_meter: float,
    ) -> Optional[Tuple[int, int]]:
        h, w = free_floor.shape[:2]
        if 0 <= row < h and 0 <= col < w and free_floor[row, col]:
            return (row, col)

        max_r = max(1, int(math.ceil(self.seed_search_radius_m * pixels_per_meter)))
        for r in range(1, max_r + 1):
            for dr in range(-r, r + 1):
                for dc in (-r, r) if abs(dr) < r else range(-r, r + 1):
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < h and 0 <= nc < w and free_floor[nr, nc]:
                        return (nr, nc)
        return None

    def compute_local_navigable_area_m2(
        self,
        robot_px: np.ndarray,
        navigable_map: np.ndarray,
        pixels_per_meter: float,
        stair_map: Optional[np.ndarray] = None,
    ) -> float:
        """BFS over navigable non-stair pixels connected to robot_px.

        Convention (obstacle_map.py): robot_px = [col, row], map indexed [row, col].
        """
        px = np.asarray(robot_px).reshape(-1)
        col = int(round(float(px[0])))
        row = int(round(float(px[1])))
        ppm = float(pixels_per_meter)
        px_area_m2 = 1.0 / (ppm * ppm)

        free_floor = navigable_map.astype(bool)
        if stair_map is not None and stair_map.shape == free_floor.shape:
            free_floor = free_floor & (~stair_map.astype(bool))

        seed = self._find_seed(col, row, free_floor, ppm)
        if seed is None:
            return 0.0

        h, w = free_floor.shape[:2]
        # Early-exit cap slightly above min_area_m2 so BFS stays < 1ms
        pixel_cap = int(math.ceil((self.min_area_m2 * 1.25) / px_area_m2)) + 16
        max_r_px = int(math.ceil(self.max_bfs_radius_m * ppm))
        max_r2 = max_r_px * max_r_px

        visited = set([seed])
        q = deque([seed])
        sr, sc = seed

        while q and len(visited) < pixel_cap:
            r, c = q.popleft()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in visited:
                    if (nr - sr) ** 2 + (nc - sc) ** 2 <= max_r2 and free_floor[nr, nc]:
                        visited.add((nr, nc))
                        q.append((nr, nc))

        return float(len(visited)) * px_area_m2

    def allow_climb_success(
        self,
        robot_px: np.ndarray,
        navigable_map: np.ndarray,
        pixels_per_meter: float,
        stair_map: Optional[np.ndarray] = None,
    ) -> Tuple[bool, float]:
        """Return (allowed, local_area_m2). Blocks if local_area_m2 < min_area_m2."""
        area_m2 = self.compute_local_navigable_area_m2(
            robot_px=robot_px,
            navigable_map=navigable_map,
            pixels_per_meter=pixels_per_meter,
            stair_map=stair_map,
        )
        return (area_m2 >= self.min_area_m2), area_m2
