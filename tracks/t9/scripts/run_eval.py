#!/usr/bin/env python3
"""run_eval.py — Evaluate a Track9Harness candidate with split-isolated scores_{split}.json.

Fixes over T8:
  - Always writes split-isolated `scores_{split}.json` (never clobbers another split's scores).
  - Portable paths derived from repo root (no hardcoded /home/teeshan paths).
  - Supports Tier 1 5-ep TARGET_SCENES gating (`--tier1-scenes scene1,scene2,... --tier1-max-eps 5`).
  - Supports passing V2_* feature flags cleanly into the Habitat eval process.
"""

import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
META_HARNESS_DIR = REPO_ROOT / "tracks/t9"
RUNS_DIR = META_HARNESS_DIR / "runs"
VALIDATE_SCRIPT = META_HARNESS_DIR / "scripts/validate_harness.py"
HABITAT_ENV_DIR = Path(os.environ.get("HABITAT_ENV_DIR", "/venv/habitat_clean"))

DEFAULT_ENV_VARS = {
    "__EGL_VENDOR_LIBRARY_FILENAMES": "/tmp/10_nvidia_535_288_01.json",
    "__GLX_VENDOR_LIBRARY_NAME": "nvidia",
    "EGL_PLATFORM": "device",
    "CUDA_VISIBLE_DEVICES": os.environ.get("EVAL_CUDA_VISIBLE_DEVICES", "1"),
    "MAGNUM_GPU_DEVICE": "0",
    "HABITAT_ENV_DEBUG": "1",
    "QWEN2_5_PORT": os.environ.get("QWEN2_5_PORT", "13181"),
    "BLIP2ITM_PORT": os.environ.get("BLIP2ITM_PORT", "13182"),
    "SAM_PORT": os.environ.get("SAM_PORT", "13183"),
    "GROUNDING_DINO_PORT": os.environ.get("GROUNDING_DINO_PORT", "13184"),
    "RAM_PORT": os.environ.get("RAM_PORT", "13185"),
    "DFINE_PORT": os.environ.get("DFINE_PORT", "13186"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", required=True, help="Path to candidate_N/ or harness/")
    p.add_argument("--split", default="val_30_t7")
    p.add_argument("--tier1-scenes", default="", help="Comma-separated TARGET_SCENES for Tier 1 5-ep gate")
    p.add_argument("--tier1-max-eps", type=int, default=5)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--keep-success-videos", action="store_true")
    p.add_argument("--extra-overrides", nargs="*", default=[])
    return p.parse_args()


def get_candidate_dir(candidate_path: str) -> Path:
    p = Path(candidate_path).resolve()
    if p.name == "harness" or (p / "__init__.py").exists():
        return p.parent
    return p


def get_harness_dir(cdir: Path) -> Path:
    return cdir / "harness"


def build_tier1_split(base_split: str, target_scenes: List[str], max_eps: int, cdir: Path) -> str:
    """Create a dynamic Tier 1 split JSON.gz with up to `max_eps` episodes from `target_scenes`."""
    hm3d_root = REPO_ROOT / "data/datasets/objectnav/hm3d/v1"
    base_dir = hm3d_root / base_split
    base_json = base_dir / f"{base_split}.json.gz"
    if not base_json.exists():
        # Fall back to standard val split if custom split not built yet
        base_dir = hm3d_root / "val"
        base_json = base_dir / "val.json.gz"
    if not base_json.exists():
        raise FileNotFoundError(f"Base split dataset not found at {base_json}")

    tier1_split = f"tier1_{cdir.name}"
    out_dir = hm3d_root / tier1_split
    out_content = out_dir / "content"
    out_content.mkdir(parents=True, exist_ok=True)

    with gzip.open(base_json, "rt") as f:
        root_meta = json.load(f)

    target_set = set(s.strip() for s in target_scenes if s.strip())
    selected_eps = []
    content_dir = base_dir / "content"
    if content_dir.exists():
        scene_files = sorted(content_dir.glob("*.json.gz"))
        for sf in scene_files:
            scene_id = sf.name.replace(".json.gz", "")
            if target_set and not any(t in scene_id for t in target_set):
                continue
            with gzip.open(sf, "rt") as f:
                sdata = json.load(f)
            eps = sdata.get("episodes", [])
            if not eps:
                continue
            take = eps[: max(1, max_eps - len(selected_eps))]
            if take:
                sdata_out = dict(sdata)
                sdata_out["episodes"] = take
                with gzip.open(out_content / sf.name, "wt") as wf:
                    json.dump(sdata_out, wf)
                selected_eps.extend(take)
            if len(selected_eps) >= max_eps:
                break

    if not selected_eps:
        raise RuntimeError(f"No episodes matched TARGET_SCENES={target_scenes} in {base_dir}")

    root_out = dict(root_meta)
    root_out["episodes"] = []
    with gzip.open(out_dir / f"{tier1_split}.json.gz", "wt") as wf:
        json.dump(root_out, wf)

    print(f"[run_eval] Built Tier 1 split '{tier1_split}' with {len(selected_eps)} episode(s) for scenes {target_scenes}")
    return tier1_split


def build_run_env(harness_dir: Path, split: str) -> dict:
    env = os.environ.copy()
    for k, v in DEFAULT_ENV_VARS.items():
        env.setdefault(k, v)
    env["ASCENT_T9_HARNESS_PATH"] = str(harness_dir)
    env["ASCENT_T9_TELEMETRY_PATH"] = str(harness_dir.parent / f"telemetry_{split}.jsonl")
    for var in (
        "ASCENT_T8_HARNESS_PATH",
        "ASCENT_T7_HARNESS_PATH",
        "ASCENT_T6_HARNESS_PATH",
        "ASCENT_T5_HARNESS_PATH",
        "ASCENT_T4_HARNESS_PATH",
        "ASCENT_T3_HARNESS_PATH",
        "ASCENT_PIPELINE_HARNESS_PATH",
        "DISPLAY",
    ):
        env.pop(var, None)

    libstdcpp = HABITAT_ENV_DIR / "lib/libstdc++.so.6"
    if libstdcpp.exists():
        env["LD_PRELOAD"] = str(libstdcpp)

    try:
        torch_lib = subprocess.check_output(
            [sys.executable, "-c", "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))"],
            text=True,
        ).strip()
    except Exception:
        torch_lib = ""

    ld_parts = [str(HABITAT_ENV_DIR / "lib"), "/usr/lib/x86_64-linux-gnu"]
    if torch_lib:
        ld_parts.append(torch_lib)
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _prune_success_videos_worker(video_dir: Path, stop_event: threading.Event):
    while not stop_event.is_set():
        for f in video_dir.glob("*success=1.00*.mp4"):
            try:
                f.unlink()
            except Exception:
                pass
        stop_event.wait(timeout=2.0)
    for f in video_dir.glob("*success=1.00*.mp4"):
        try:
            f.unlink()
        except Exception:
            pass


def run_habitat_eval(cdir: Path, split: str, extra_overrides: list, keep_success_videos: bool = False) -> Path:
    harness_dir = get_harness_dir(cdir)
    log_path = cdir / f"{split}.log"
    video_dir = cdir / f"{split}_videos"
    tb_dir = cdir / f"tb_{split}"
    stats_dir = cdir / f"stats_{split}"
    video_dir.mkdir(parents=True, exist_ok=True)

    overrides = [
        f"habitat_baselines.eval.split={split}",
        f"habitat_baselines.video_dir={video_dir}",
        f"habitat_baselines.tensorboard_dir={tb_dir}",
        f"habitat_baselines.checkpoint_folder={stats_dir}",
        'habitat_baselines.eval.video_option=["disk"]',
        "habitat.simulator.habitat_sim_v0.gpu_device_id=0",
    ] + extra_overrides

    cmd = [sys.executable, "-u", "-m", "ascent.run"] + overrides
    env = build_run_env(harness_dir, split)

    print(f"\n{'='*60}\nRunning: {' '.join(cmd)}\nHarness: {harness_dir}\nSplit:   {split}\nLog:     {log_path}\n{'='*60}\n")

    stop_event = threading.Event()
    watcher = None
    if not keep_success_videos:
        watcher = threading.Thread(target=_prune_success_videos_worker, args=(video_dir, stop_event), daemon=True)
        watcher.start()

    t0 = time.time()
    with open(log_path, "w") as logf:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=logf, stderr=logf)
    elapsed = time.time() - t0

    if watcher is not None:
        stop_event.set()
        watcher.join(timeout=10)

    print(f"\nEval finished in {elapsed:.0f}s (exit code {proc.returncode})")
    print(log_path.read_text(errors="replace")[-3000:])
    return log_path


def parse_metrics(log_path: Path) -> dict:
    metrics = {}
    text = log_path.read_text(errors="replace")
    for m in re.finditer(r'\{[^{}]*"success"[^{}]*\}', text):
        try:
            metrics.update(json.loads(m.group()))
        except json.JSONDecodeError:
            pass

    success_matches = re.findall(r"Till Now Average Success rate:\s*([\d.]+)%\s*\((\d+) out of (\d+)\)", text)
    spl_matches = re.findall(r"Till Now Average Spl:\s*([\d.]+)%", text)
    dtg_matches = re.findall(r"Till Now Average Dtg:\s*([\d.]+)", text)

    if success_matches:
        pct, _, total = success_matches[-1]
        metrics["success"] = float(pct) / 100.0
        metrics["num_episodes"] = int(total)
    if spl_matches:
        metrics["spl"] = float(spl_matches[-1]) / 100.0
    if dtg_matches:
        metrics["distance_to_goal"] = float(dtg_matches[-1])
    return metrics


def write_scores(cdir: Path, metrics: dict, split: str) -> Path:
    """Always write split-isolated `scores_{split}.json` (never clobbers other splits)."""
    payload = {
        "harness": str(get_harness_dir(cdir)),
        "split": split,
        "v2_flags": {k: v for k, v in os.environ.items() if k.startswith("V2_")},
        "metrics": metrics,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    split_scores_path = cdir / f"scores_{split}.json"
    split_scores_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSplit-isolated scores written to {split_scores_path}")
    print(json.dumps(metrics, indent=2))
    return split_scores_path


def main():
    args = parse_args()
    cdir = get_candidate_dir(args.candidate)
    split = args.split

    print(f"\n=== ASCENT Track 9 (v2): run_eval ===")
    print(f"Candidate: {cdir}")
    print(f"Split:     {split}")

    res = subprocess.run([sys.executable, str(VALIDATE_SCRIPT), str(cdir)], capture_output=False)
    if res.returncode != 0:
        print("Validation failed. Aborting.")
        sys.exit(1)

    if args.dry_run:
        print("--dry-run: validation passed, stopping before eval.")
        sys.exit(0)

    if args.tier1_scenes:
        scenes = [s.strip() for s in args.tier1_scenes.split(",") if s.strip()]
        split = build_tier1_split(split, scenes, args.tier1_max_eps, cdir)

    log_path = run_habitat_eval(cdir, split, args.extra_overrides, keep_success_videos=args.keep_success_videos)
    metrics = parse_metrics(log_path)
    if not metrics:
        print("WARNING: could not parse metrics from log.")
        metrics = {"parse_error": True}
    write_scores(cdir, metrics, split)


if __name__ == "__main__":
    main()
