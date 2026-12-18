"""
patch.py — apply() monkey-patches for Track9Harness (T7 candidate_10 + ASCENT v2).

Preserves all T7 candidate_10 fixes (Fix 0..5, Fix 10) and layers feature-flagged
ASCENT v2 modules controlled by V2_* environment variables:
  1. V2_USE_VLM_FOR_LLM=1     : Swap Qwen2.5-7B planner client to Qwen2.5-VL-7B (vLLM :8000)
  2. V2_VERIFY_BEFORE_STOP=1  : Side-by-side VerifyBeforeStop + 3D RejectedFPRegistry (r=0.75m)
  3. V2_LANDING_STAIR_GUARD=1 : Block climb_stair_success if local BFS floor area < 2.5 m^2
  4. V2_USE_WAYPOINT_GRAPH=1  : Run B Unified 3D WaypointGraph + Visual SoM VLM planner
                                (and retire Places365 + RAM++ via V2_RETIRE_PLACES_RAM=1)
"""

import numpy as np

from ascent.v2.config import get_v2_config
from ascent.v2.vlm_client import V2VLMClient
from ascent.v2.verify_before_stop import RejectedFPRegistry, VerifyBeforeStop
from ascent.v2.stair_guard import LandingAreaStairGuard
from ascent.v2.waypoint_graph import UnifiedWaypointGraph, VisualSoMPlanner


class PatchMixin:
    def apply(self) -> None:
        import ascent.ascent_policy as _ap_mod
        import ascent.llm_planner as _lp_mod
        import ascent.map_controller as _mc_mod
        import ascent.mapping.object_point_cloud_map as _opcm_mod
        import ascent.mapping.obstacle_map as _om_mod

        cfg = get_v2_config()
        print(
            f"[V2_INIT] run={cfg.run_name} dp78={cfg.fix_dp7_dp8} "
            f"vlm_llm={cfg.use_vlm_for_llm} verify={cfg.verify_before_stop}(r={cfg.reject_radius_m}m) "
            f"landing_guard={cfg.landing_stair_guard}(min={cfg.min_landing_area_m2}m2) "
            f"waypoint_graph={cfg.use_waypoint_graph}(retire_pr={cfg.retire_places_ram})"
        )

        # Shared v2 instances
        vlm_client = V2VLMClient(
            base_url=cfg.vlm_base_url,
            model=cfg.vlm_model,
            timeout=cfg.vlm_timeout_s,
        )
        verifier = VerifyBeforeStop(vlm_client=vlm_client)
        fp_registry = RejectedFPRegistry(radius_m=cfg.reject_radius_m)
        stair_guard = LandingAreaStairGuard(min_area_m2=cfg.min_landing_area_m2)
        waypoint_graphs = {}  # env -> UnifiedWaypointGraph
        som_planner = VisualSoMPlanner(vlm_client=vlm_client)

        # T7 candidate_10 shared state
        _gcts_streak = {}
        _NOQUIT_MIN_STEPS = 400
        _MAX_RESCUES = 2
        _CENTROID_BYPASS_STEPS = 8
        _N_EARLY_STAIR_DISABLE = 10
        _PASSIVE_STAIR_HYSTERESIS = 350
        _ep_state = {}
        _best_det_cache = {}  # env -> {"rgb", "bbox", "conf", "step"}

        def _reset_ep_state(env):
            _ep_state[env] = {"rescues": 0, "floor_init_done": set()}
            _gcts_streak[env] = 0
            _best_det_cache[env] = None
            fp_registry.reset(env)
            waypoint_graphs[env] = UnifiedWaypointGraph(
                dedup_radius_m=cfg.object_dedup_radius_m,
                object_min_conf=cfg.object_min_conf,
                standoff_min_m=cfg.standoff_min_m,
                standoff_max_m=cfg.standoff_max_m,
            )

        # ── V2-LLM-Swap: route Ascent_LLM_Planner._llm to Qwen2.5-VL-7B vLLM ──
        if cfg.use_vlm_for_llm:
            _orig_lp_init = _lp_mod.Ascent_LLM_Planner.__init__

            def _v2_lp_init(lp_self, *args, **kwargs):
                _orig_lp_init(lp_self, *args, **kwargs)
                lp_self._llm = vlm_client
                print(f"[V2_LLM_SWAP] Ascent_LLM_Planner._llm -> {cfg.vlm_model} @ {cfg.vlm_base_url}")

            _lp_mod.Ascent_LLM_Planner.__init__ = _v2_lp_init

        # ── Fix 0: extract_frontiers_with_image KeyError guard ───────────────
        _orig_extract_fvi = _om_mod.ObstacleMap.extract_frontiers_with_image

        def _safe_extract_fvi(om_self, frontier):
            key = tuple(frontier)
            if key not in om_self.frontier_visualization_info:
                rgb_steps = getattr(om_self, "_each_step_rgb", {})
                fallback_step = max(rgb_steps.keys()) if rgb_steps else 0
                fallback_rgb = rgb_steps.get(fallback_step)
                if fallback_rgb is None:
                    fallback_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
                return fallback_step, fallback_rgb
            return _orig_extract_fvi(om_self, frontier)

        _om_mod.ObstacleMap.extract_frontiers_with_image = _safe_extract_fvi

        # ── V2-LandingAreaStairGuard + branch telemetry on _process_stair_climb_state ──
        _orig_process_stair = _mc_mod.Map_Controller._process_stair_climb_state

        def _patched_process_stair(mc_self, env, robot_xy, robot_px, stair_map, climb_direction):
            reach_centroid = mc_self._reach_stair_centroid[env]
            om = mc_self._obstacle_map[env]
            paused = om._climb_stair_paused_step
            in_map_before = mc_self.is_robot_in_stair_map_fast(env, robot_px, stair_map)[0]
            climb_over_before = mc_self._climb_stair_over[env]

            # Landing-area stair guard: block premature climb_stair_success on small landings
            if cfg.landing_stair_guard and reach_centroid and (not in_map_before) and paused < 30:
                allowed, area_m2 = stair_guard.allow_climb_success(
                    robot_px=robot_px[0],
                    navigable_map=om._navigable_map,
                    pixels_per_meter=om.pixels_per_meter,
                    stair_map=stair_map,
                )
                if not allowed:
                    print(
                        f"[V2_STAIR_LANDING_GUARD] env={env} BLOCKED climb_stair_success: "
                        f"bfs_area={area_m2:.2f}m2 < {cfg.min_landing_area_m2:.2f}m2 "
                        f"paused={paused} dir={climb_direction}"
                    )
                    self._write_telemetry({
                        "t": "stair_landing_guard",
                        "ep": self._ep_counter,
                        "env": env,
                        "area_m2": round(area_m2, 3),
                        "blocked": True,
                    })
                    return
                else:
                    print(
                        f"[V2_STAIR_LANDING_GUARD] env={env} ALLOWED climb_stair_success: "
                        f"bfs_area={area_m2:.2f}m2 >= {cfg.min_landing_area_m2:.2f}m2"
                    )

            _orig_process_stair(mc_self, env, robot_xy, robot_px, stair_map, climb_direction)

            climb_over_after = mc_self._climb_stair_over[env]
            success_fired = climb_over_after and not climb_over_before
            if reach_centroid:
                if success_fired:
                    outcome = "SUCCESS"
                elif not in_map_before and paused >= 30:
                    outcome = "FAILURE_PAUSED"
                else:
                    outcome = "PENDING"
                print(
                    f"[T6_STAIR_CLIMB_EVAL] env={env} "
                    f"paused_step={paused} in_stair_map={in_map_before} "
                    f"reach_centroid={reach_centroid} climb_direction={climb_direction} "
                    f"→ {outcome}"
                    f"  # src: map_controller.py:Map_Controller._process_stair_climb_state"
                )

        _mc_mod.Map_Controller._process_stair_climb_state = _patched_process_stair

        # ── Fix 1: No-quit rescue + episode reset hook ───────────────────────
        _orig_explore = _ap_mod.Ascent_Policy._explore

        def _patched_explore(policy_self, observations, env, masks):
            if policy_self._num_steps[env] == 0 or env not in _ep_state:
                _reset_ep_state(env)

            result = _orig_explore(policy_self, observations, env, masks)

            steps_used = policy_self._num_steps[env]
            st = _ep_state[env]
            if (
                result.item() != 0
                or steps_used >= _NOQUIT_MIN_STEPS
                or st["rescues"] >= _MAX_RESCUES
            ):
                return result

            st["rescues"] += 1
            print(
                f"[T6_NOQUIT] env={env} step={steps_used} — early frontier exhaustion, "
                f"rescue {st['rescues']}/{_MAX_RESCUES}"
            )
            om = policy_self._map_controller._obstacle_map[env]
            om._disabled_frontiers.clear()
            om._disabled_frontiers_px = np.array([], dtype=np.float64).reshape(0, 2)
            om._this_floor_explored = False
            om._reinitialize_flag = False
            om._explored_up_stair = False
            om._explored_down_stair = False
            return policy_self._handle_stairwell_reinitialization(env, masks)

        _ap_mod.Ascent_Policy._explore = _patched_explore

        # Also reset v2 state on Ascent_Policy._reset
        _orig_policy_reset = _ap_mod.Ascent_Policy._reset

        def _patched_policy_reset(policy_self, env):
            _orig_policy_reset(policy_self, env)
            _reset_ep_state(env)

        _ap_mod.Ascent_Policy._reset = _patched_policy_reset

        # ── Fix 2: Stair centroid bypass ─────────────────────────────────────
        _orig_climb_stair = _ap_mod.Ascent_Policy._climb_stair

        def _patched_climb_stair(policy_self, observations, env, ori_masks):
            mc = policy_self._map_controller
            paused = mc._obstacle_map[env]._climb_stair_paused_step
            centroid_reached = mc._reach_stair_centroid[env]
            if not centroid_reached and paused >= _CENTROID_BYPASS_STEPS:
                print(
                    f"[T6_CENTROID_BYPASS] env={env} paused={paused} — "
                    f"forcing Phase 2 (carrot strategy)"
                )
                mc._reach_stair_centroid[env] = True
            return _orig_climb_stair(policy_self, observations, env, ori_masks)

        _ap_mod.Ascent_Policy._climb_stair = _patched_climb_stair

        # ── Fix 3: Double floor re-init guard ────────────────────────────────
        _orig_new_floor_init = _mc_mod.Map_Controller._handle_new_floor_initialization

        def _patched_new_floor_init(mc_self, env, climb_direction):
            if env not in _ep_state:
                _reset_ep_state(env)

            target_floor = mc_self._cur_floor_index[env] + (
                1 if climb_direction == 1 else -1
            )
            done_set = _ep_state[env]["floor_init_done"]

            if target_floor in done_set:
                print(
                    f"[T6_INIT_GUARD] env={env} — skipping duplicate init for "
                    f"floor {target_floor}"
                )
                if climb_direction == 1:
                    mc_self._obstacle_map[env]._explored_up_stair = True
                    mc_self._cur_floor_index[env] += 1
                else:
                    mc_self._obstacle_map[env]._explored_down_stair = True
                    mc_self._cur_floor_index[env] -= 1
                mc_self._update_current_maps(env)
                om = mc_self._obstacle_map[env]
                if hasattr(om, "frontier_visualization_info"):
                    om.frontier_visualization_info = {}
                return

            done_set.add(target_floor)
            _orig_new_floor_init(mc_self, env, climb_direction)
            om = mc_self._obstacle_map[env]
            if hasattr(om, "frontier_visualization_info"):
                om.frontier_visualization_info = {}

        _mc_mod.Map_Controller._handle_new_floor_initialization = _patched_new_floor_init

        # ── Fix 4 + Fix 5: Early gcts disable + ring-expansion centroid snap ─
        _orig_gcts = _ap_mod.Ascent_Policy._get_close_to_stair

        def _patched_gcts(policy_self, observations, env, ori_masks):
            _gcts_streak[env] = _gcts_streak.get(env, 0) + 1
            streak = _gcts_streak[env]

            if streak >= _N_EARLY_STAIR_DISABLE:
                mc = policy_self._map_controller
                om = mc._obstacle_map[env]
                direction = mc._climb_stair_flag[env]
                frontiers = (
                    om._up_stair_frontiers
                    if direction == 1
                    else om._down_stair_frontiers
                )
                if frontiers.size > 0:
                    target_stair_point = frontiers[0]
                    print(
                        f"[T6_EARLY_STAIR_DISABLE] env={env} streak={streak} "
                        f"direction={direction} stair_frontier={target_stair_point}"
                    )
                    mc._disable_stair_and_reset_state(env, target_stair_point)
                    _gcts_streak[env] = 0
                    return policy_self._explore(observations, env, ori_masks)

            if streak == 1:
                mc = policy_self._map_controller
                om = mc._obstacle_map[env]
                direction = mc._climb_stair_flag[env]
                fpx = (
                    om._up_stair_frontiers_px
                    if direction == 1
                    else om._down_stair_frontiers_px
                )
                if fpx is not None and np.asarray(fpx).size > 0:
                    centroid_px = np.asarray(fpx)[0]
                    try:
                        from ascent.harness_bridge import get_harness
                        snapped = get_harness().custom_stair_approach(
                            env, centroid_px, om._navigable_map, om.pixels_per_meter
                        )
                    except Exception as e:
                        print(f"[T7_CENTROID_SNAP_WIRED] env={env} snap_error={e}")
                        snapped = None

                    if snapped is not None and not np.array_equal(snapped, centroid_px):
                        snapped_arr = np.array([snapped])
                        if direction == 1:
                            om._up_stair_frontiers_px = snapped_arr
                            om._up_stair_frontiers = om._px_to_xy(snapped_arr)
                        else:
                            om._down_stair_frontiers_px = snapped_arr
                            om._down_stair_frontiers = om._px_to_xy(snapped_arr)

            return _orig_gcts(policy_self, observations, env, ori_masks)

        _ap_mod.Ascent_Policy._get_close_to_stair = _patched_gcts

        # ── Fix 10: Post-floor-switch passive stair detection hysteresis ─────
        _orig_detect_passive = _mc_mod.Map_Controller._detect_passive_stair_entry

        def _patched_detect_passive(mc_self, env, robot_px):
            floor_step = mc_self._obstacle_map[env]._floor_num_steps
            if floor_step < _PASSIVE_STAIR_HYSTERESIS:
                print(
                    f"[T7_PASSIVE_HYS_10] env={env} floor_step={floor_step} — "
                    f"suppressed passive stair detection (hysteresis={_PASSIVE_STAIR_HYSTERESIS})"
                )
                return
            return _orig_detect_passive(mc_self, env, robot_px)

        _mc_mod.Map_Controller._detect_passive_stair_entry = _patched_detect_passive

        # ── V2-VerifyBeforeStop + 3D RejectedFPRegistry (r=0.75m) ────────────
        if cfg.verify_before_stop:
            _orig_opcm_update = _opcm_mod.ObjectPointCloudMap.update_map

            def _v2_opcm_update(om_self, object_name, *args, **kwargs):
                _orig_opcm_update(om_self, object_name, *args, **kwargs)
                # Strip any newly inserted points falling inside rejected 3D spheres
                if object_name in om_self.clouds and len(om_self.clouds[object_name]) > 0:
                    # Check env=0 (or all tracked envs if single-env)
                    pts = om_self.clouds[object_name]
                    keep = fp_registry.mask_point_cloud(0, pts, category=object_name)
                    if not np.all(keep):
                        if np.any(keep):
                            om_self.clouds[object_name] = pts[keep]
                        else:
                            del om_self.clouds[object_name]
                            om_self.last_target_coord = None

            _opcm_mod.ObjectPointCloudMap.update_map = _v2_opcm_update

            # Cache the best detection frame (rgb, bbox, conf, step) during approach so
            # VerifyBeforeStop never runs blind when the target leaves FOV at dist <= 0.6m
            # (e.g., wall-mounted TV above fireplace, close-up toilet/chair).
            _orig_update_obj_det = _mc_mod.Map_Controller._update_object_map_with_stair_and_person

            def _v2_cache_best_det(mc_self, height, width, observations_cache, non_coco_caption, num_steps, try_to_navigate):
                _orig_update_obj_det(mc_self, height, width, observations_cache, non_coco_caption, num_steps, try_to_navigate)
                for env in range(mc_self._num_envs):
                    td = mc_self.target_detection_list[env]
                    if td is None or not hasattr(td, "boxes") or len(td.boxes) == 0:
                        continue
                    rgb_cur = observations_cache[env].get("rgb")
                    if rgb_cur is None:
                        continue
                    best_i = int(np.argmax(td.logits)) if len(td.logits) > 0 else 0
                    conf = float(td.logits[best_i]) if len(td.logits) > 0 else 0.0
                    bbox = tuple(float(x) for x in td.boxes[best_i])
                    step_n = int(num_steps[env])
                    prev = _best_det_cache.get(env)
                    # Update on first detection, higher/comparable confidence as agent approaches, or stale cache
                    if prev is None or conf >= prev["conf"] - 0.05 or (step_n - prev["step"]) > 35:
                        _best_det_cache[env] = {
                            "rgb": rgb_cur.copy(),
                            "bbox": bbox,
                            "conf": conf,
                            "step": step_n,
                        }

            _mc_mod.Map_Controller._update_object_map_with_stair_and_person = _v2_cache_best_det

            _orig_navigate = _ap_mod.Ascent_Policy._navigate

            def _v2_navigate(policy_self, observations, goal, stop=False, env=0, ori_masks=None, stop_radius=0.9):
                if env not in _ep_state:
                    _reset_ep_state(env)

                action = _orig_navigate(
                    policy_self, observations, goal, stop=stop, env=env, ori_masks=ori_masks, stop_radius=stop_radius
                )

                # Intercept ONLY when _navigate actually decided to STOP (action == 0)
                if action is None or int(action.item()) != 0:
                    return action

                if fp_registry.count(env) >= cfg.verify_max_rejects_per_ep:
                    print(
                        f"[V2_VERIFY_STOP] env={env} max_rejects={cfg.verify_max_rejects_per_ep} reached -> ALLOW STOP"
                    )
                    return action

                mc = policy_self._map_controller
                target_key = mc._target_object[env]
                rgb = policy_self._observations_cache[env].get("rgb")
                if rgb is None:
                    return action

                # Prefer live bbox on stop frame; fall back to cached best-detection (rgb, bbox)
                # so we never verify a blind 0.6m close-up where the target has left the camera FOV.
                verify_rgb = rgb
                bbox = None
                verify_source = "live_no_bbox"
                td = mc.target_detection_list[env]
                if td is not None and hasattr(td, "boxes") and len(td.boxes) > 0:
                    best_i = int(np.argmax(td.logits)) if len(td.logits) > 0 else 0
                    bbox = tuple(float(x) for x in td.boxes[best_i])
                    verify_source = "live_bbox"
                elif _best_det_cache.get(env) is not None:
                    cached = _best_det_cache[env]
                    verify_rgb = cached["rgb"]
                    bbox = cached["bbox"]
                    verify_source = f"cached_bbox_step{cached['step']}"

                res = verifier.verify(rgb=verify_rgb, target_category=target_key, bbox=bbox)
                print(
                    f"[V2_VERIFY_STOP] env={env} step={policy_self._num_steps[env]} "
                    f"target={target_key} source={verify_source} verdict={res.verdict} conf={res.confidence:.2f} "
                    f"saw={res.what_it_actually_is!r} reason={res.reason!r}"
                )
                self._write_telemetry({
                    "t": "verify_stop",
                    "ep": self._ep_counter,
                    "env": env,
                    "step": int(policy_self._num_steps[env]),
                    "target": target_key,
                    "source": verify_source,
                    "verdict": res.verdict,
                    "conf": round(res.confidence, 3),
                    "saw": res.what_it_actually_is,
                    "reason": res.reason[:200],
                    "has_bbox": bbox is not None,
                })

                if res.accepted:
                    return action

                # REJECT: clear detection cache, register 3D sphere (r=0.75m), mask out object map, resume exploring
                _best_det_cache[env] = None
                obj_map = mc._object_map[env]
                pos_3d = np.array([float(goal[0]), float(goal[1]), 0.0], dtype=np.float64)
                try:
                    if target_key in obj_map.clouds and len(obj_map.clouds[target_key]) > 0:
                        curr_pos = policy_self._observations_cache[env]["tf_camera_to_episodic"][:3, 3]
                        t_cloud = obj_map.get_target_cloud(target_key)
                        if len(t_cloud) > 0:
                            closest = obj_map._get_closest_point(t_cloud, curr_pos)
                            pos_3d = np.asarray(closest[:3], dtype=np.float64)
                except Exception:
                    pass

                fp_registry.add(
                    env=env,
                    pos=pos_3d,
                    category=target_key,
                    step=int(policy_self._num_steps[env]),
                    reason=res.reason,
                )
                removed = fp_registry.mask_object_map(
                    env=env,
                    obj_map=obj_map,
                    pos=pos_3d,
                    category=target_key,
                    target_key=target_key,
                )
                print(
                    f"[V2_FP_MASKED] env={env} pos={np.round(pos_3d, 2).tolist()} "
                    f"r={cfg.reject_radius_m}m removed_pts={removed} total_rejected={fp_registry.count(env)}"
                )

                policy_self._called_stop[env] = False
                mc._double_check_goal[env] = False
                policy_self._try_to_navigate[env] = False
                policy_self._try_to_navigate_step[env] = 0
                return policy_self._explore(observations, env, ori_masks)

            _ap_mod.Ascent_Policy._navigate = _v2_navigate

        # ── V2-WaypointGraph + Visual SoM Planner (flag-gated for Run B) ─────
        if cfg.retire_places_ram:
            def _noop_scene_info(mc_self, env, cur_rgb):
                step_idx = mc_self._obstacle_map[env]._floor_num_steps
                mc_self._object_map[env].each_step_objects[step_idx] = []
                mc_self._object_map[env].each_step_rooms[step_idx] = "unknown"

            _mc_mod.Map_Controller._update_current_step_scene_info = _noop_scene_info
            print("[V2_RETIRE_PLACES_RAM] Places365 + RAM++ retired (skipped per step)")

        if cfg.use_waypoint_graph:
            _orig_update_obj = _mc_mod.Map_Controller._update_object_map_with_stair_and_person

            def _v2_update_obj(mc_self, height, width, observations_cache, non_coco_caption, num_steps, try_to_navigate):
                _orig_update_obj(mc_self, height, width, observations_cache, non_coco_caption, num_steps, try_to_navigate)
                for env in range(mc_self._num_envs):
                    if env not in waypoint_graphs:
                        _reset_ep_state(env)
                    if mc_self._obstacle_map[env]._floor_num_steps == 0:
                        continue
                    obs = observations_cache[env]
                    wg = waypoint_graphs[env]
                    floor_idx = mc_self._cur_floor_index[env]
                    wg.mark_visited_near(floor_idx, obs["robot_xy"])
                    wg.update_objects_from_dfine(
                        floor_idx=floor_idx,
                        coco_detections=mc_self.coco_detection_list[env],
                        depth=obs["depth"],
                        tf_camera_to_episodic=obs["tf_camera_to_episodic"],
                        min_depth=obs["min_depth"],
                        max_depth=obs["max_depth"],
                        fx=obs["fx"],
                        fy=obs["fy"],
                        obstacle_map=mc_self._obstacle_map[env],
                        robot_xy=obs["robot_xy"],
                        step=int(num_steps[env]),
                    )

            _mc_mod.Map_Controller._update_object_map_with_stair_and_person = _v2_update_obj

            _orig_best_frontier = _lp_mod.Ascent_LLM_Planner._get_best_frontier_with_llm
            _som_state = {}  # env -> {"goal": np.ndarray|None, "last_call_step": int, "kind": str}

            def _v2_best_frontier(
                lp_self,
                observations_cache,
                obstacle_map,
                value_map,
                object_map,
                obstacle_map_list,
                value_map_list,
                object_map_list,
                frontiers,
                env=0,
                topk=3,
                use_multi_floor=True,
                floor_num=None,
                cur_floor_index=None,
                num_steps=None,
                last_frontier_distance=None,
                frontier_stick_step=None,
            ):
                if env not in waypoint_graphs or (num_steps and int(num_steps[env]) <= 1):
                    _reset_ep_state(env)
                    _som_state[env] = {"goal": None, "last_call_step": -999, "kind": ""}
                wg = waypoint_graphs[env]
                st_som = _som_state.setdefault(env, {"goal": None, "last_call_step": -999, "kind": ""})
                fl = cur_floor_index[env] if cur_floor_index else 0
                step_n = int(num_steps[env]) if num_steps else 0
                obs = observations_cache[env]
                robot_xy = obs["robot_xy"]
                robot_heading = float(obs.get("robot_heading", 0.0))

                wg.update_frontiers_and_portals(
                    floor_idx=fl,
                    frontiers=frontiers,
                    obstacle_map=obstacle_map[env],
                    robot_xy=robot_xy,
                    step=step_n,
                    disabled_frontiers=obstacle_map[env]._disabled_frontiers,
                )

                # Commit to active SoM waypoint until reached (<0.9m after 5-step cooldown), stuck, disabled, or 15 steps elapsed
                active_goal = st_som.get("goal")
                stick = int(frontier_stick_step[env]) if frontier_stick_step else 0
                steps_since = step_n - st_som.get("last_call_step", -999)
                if (
                    active_goal is not None
                    and tuple(active_goal) not in obstacle_map[env]._disabled_frontiers
                    and (steps_since < 5 or float(np.linalg.norm(active_goal - robot_xy)) > 0.9)
                    and steps_since < 15
                    and stick < 15
                ):
                    lp_self._handle_frontier_stick_and_disable(
                        active_goal, robot_xy, env,
                        last_frontier_distance or [1], frontier_stick_step or [1], obstacle_map,
                    )
                    lp_self._last_frontier[env] = active_goal
                    lp_self._last_value[env] = 1.0
                    return active_goal, 1.0

                candidates = wg.get_candidate_nodes(fl, robot_xy, max_nodes=cfg.som_max_nodes)
                if len(candidates) <= 1:
                    st_som["goal"] = None
                    return _orig_best_frontier(
                        lp_self, observations_cache, obstacle_map, value_map, object_map,
                        obstacle_map_list, value_map_list, object_map_list, frontiers,
                        env=env, topk=topk, use_multi_floor=use_multi_floor,
                        floor_num=floor_num or [1], cur_floor_index=cur_floor_index or [0],
                        num_steps=num_steps or [1],
                        last_frontier_distance=last_frontier_distance or [1],
                        frontier_stick_step=frontier_stick_step or [1],
                    )

                target_cat = lp_self._target_object[env].split("|")[0]
                chosen_idx, reason, raw = som_planner.select_waypoint(
                    target_object=target_cat,
                    obstacle_map=obstacle_map[env],
                    robot_xy=robot_xy,
                    robot_heading=robot_heading,
                    candidates=candidates,
                    current_rgb=obs.get("rgb"),
                )
                chosen = candidates[min(max(0, chosen_idx), len(candidates) - 1)]
                print(
                    f"[V2_SOM_PLANNER] env={env} step={step_n} chosen=[{chosen_idx + 1}/{len(candidates)}] "
                    f"kind={chosen.kind} label={chosen.label} nav_xy={np.round(chosen.nav_xy, 2).tolist()} "
                    f"reason={reason!r}"
                )
                self._write_telemetry({
                    "t": "som_planner",
                    "ep": self._ep_counter,
                    "env": env,
                    "step": step_n,
                    "n_candidates": len(candidates),
                    "chosen_idx": chosen_idx,
                    "kind": chosen.kind,
                    "label": chosen.label,
                    "parsed_ok": reason != "parse_failed",
                })

                lp_self.vlm_response[env] = f"SoM [{chosen_idx + 1}] {chosen.kind}:{chosen.label} — {reason}"
                if chosen.kind == "portal":
                    st_som["goal"] = None
                    st_som["last_call_step"] = step_n
                    direction = chosen.meta.get("direction", "up")
                    return chosen.nav_xy, (-100 if direction == "up" else -200)

                st_som["goal"] = chosen.nav_xy.copy()
                st_som["last_call_step"] = step_n
                st_som["kind"] = chosen.kind
                lp_self._handle_frontier_stick_and_disable(
                    chosen.nav_xy, robot_xy, env,
                    last_frontier_distance or [1], frontier_stick_step or [1], obstacle_map,
                )
                lp_self._last_frontier[env] = chosen.nav_xy
                lp_self._last_value[env] = 1.0
                return chosen.nav_xy, 1.0

            _lp_mod.Ascent_LLM_Planner._get_best_frontier_with_llm = _v2_best_frontier
