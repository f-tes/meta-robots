#!/usr/bin/env python3
"""Offline VerifyBeforeStop benchmark on saved val_200 false-positive videos.

Crops the top-left RGB panel (y=56:512, x=0:608 — excluding the white failure-cause
header strip) from the final frame of each `*false_positive.mp4` video, runs
`VerifyBeforeStop` against Qwen/Qwen2.5-VL-7B-Instruct on vLLM, and reports
the per-category and overall FP rejection rates.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import json
import os
from pathlib import Path
import re
import sys
import time

import cv2

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ascent.v2.verify_before_stop import VerifyBeforeStop, normalize_category


# Top-left RGB panel bounds in ASCENT 960px-tall composite videos (all widths 2352/2560/3552)
RGB_Y0, RGB_Y1 = 56, 512
RGB_X0, RGB_X1 = 0, 608


def extract_stop_rgb(video_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame = None
    for offset in (1, 2, 3, 5):
        pos = max(0, n_frames - offset)
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            break
    cap.release()
    if frame is None:
        raise RuntimeError(f"Could not decode final frame of {video_path}")
    h, w = frame.shape[:2]
    y1 = min(h, RGB_Y1)
    x1 = min(w, RGB_X1)
    panel_bgr = frame[RGB_Y0:y1, RGB_X0:x1]
    panel_rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)
    return panel_rgb, n_frames, (w, h)


def parse_video_metadata(video_path: str) -> dict:
    name = os.path.basename(video_path)
    m = re.match(
        r"scene=(?P<scene>[^-]+)-episode=(?P<ep>\d+)-goal=(?P<goal>[^-]+)-.*num_steps=(?P<steps>[\d.]+)",
        name,
    )
    if not m:
        return {"filename": name, "scene": "unknown", "episode": -1, "goal": "unknown", "steps": -1}
    return {
        "filename": name,
        "scene": m.group("scene"),
        "episode": int(m.group("ep")),
        "goal": normalize_category(m.group("goal")),
        "steps": float(m.group("steps")),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--video-dir",
        default=str(REPO_ROOT / "tracks/t7/runs/candidate_10/val_200_t7_videos"),
    )
    p.add_argument("--vlm-url", default=os.environ.get("V2_VLM_URL", "http://localhost:8000/v1"))
    p.add_argument("--vlm-model", default=os.environ.get("V2_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct"))
    p.add_argument(
        "--output",
        default=str(REPO_ROOT / "tracks/t9/offline_verify_fp_results.json"),
    )
    args = p.parse_args()

    videos = sorted(glob.glob(os.path.join(args.video_dir, "*false_positive.mp4")))
    if not videos:
        print(f"No *false_positive.mp4 videos found in {args.video_dir}")
        sys.exit(1)

    verifier = VerifyBeforeStop(base_url=args.vlm_url, model=args.vlm_model, timeout=60.0)
    if not verifier.vlm.is_healthy():
        print(f"ERROR: vLLM server not healthy at {args.vlm_url}")
        sys.exit(1)

    print(f"Running offline VerifyBeforeStop on {len(videos)} false-positive videos...")
    print(f"VLM endpoint: {args.vlm_url}  model: {args.vlm_model}\n")

    results = []
    by_cat = defaultdict(lambda: {"total": 0, "rejected": 0, "accepted": 0, "parse_ok": 0})
    t0 = time.time()

    for idx, vpath in enumerate(videos, start=1):
        meta = parse_video_metadata(vpath)
        goal = meta["goal"]
        rgb, n_frames, wh = extract_stop_rgb(vpath)
        t_call = time.time()
        res = verifier.verify(rgb=rgb, target_category=goal, bbox=None)
        dt = time.time() - t_call

        by_cat[goal]["total"] += 1
        if res.verdict == "REJECT":
            by_cat[goal]["rejected"] += 1
        else:
            by_cat[goal]["accepted"] += 1
        if res.parse_ok:
            by_cat[goal]["parse_ok"] += 1

        rec = {
            **meta,
            "video_size": list(wh),
            "n_frames": n_frames,
            "verdict": res.verdict,
            "confidence": res.confidence,
            "what_it_actually_is": res.what_it_actually_is,
            "reason": res.reason,
            "parse_ok": res.parse_ok,
            "latency_s": round(dt, 3),
        }
        results.append(rec)
        print(
            f"[{idx:02d}/{len(videos)}] {meta['scene']} ep={meta['episode']:>2} "
            f"goal={goal:<12} -> {res.verdict:<6} (conf={res.confidence:.2f}, {dt:.2f}s) "
            f"saw={res.what_it_actually_is!r} | {res.reason[:85]}"
        )

    elapsed = time.time() - t0
    total = len(results)
    total_rejected = sum(1 for r in results if r["verdict"] == "REJECT")
    total_parse_ok = sum(1 for r in results if r["parse_ok"])

    print("\n" + "=" * 72)
    print("OFFLINE VerifyBeforeStop FP REJECTION SUMMARY (val_200 false_positive)")
    print("=" * 72)
    print(f"{'Category':<16} {'Rejected':>10} {'Total':>8} {'FP Reject Rate':>16}")
    print("-" * 72)
    summary_by_cat = {}
    for cat in sorted(by_cat.keys(), key=lambda c: (-by_cat[c]["total"], c)):
        s = by_cat[cat]
        rate = 100.0 * s["rejected"] / max(1, s["total"])
        summary_by_cat[cat] = {
            "rejected": s["rejected"],
            "accepted": s["accepted"],
            "total": s["total"],
            "rejection_rate": round(s["rejected"] / max(1, s["total"]), 4),
        }
        print(f"{cat:<16} {s['rejected']:>10} {s['total']:>8} {rate:>15.1f}%")
    print("-" * 72)
    overall_rate = 100.0 * total_rejected / max(1, total)
    print(f"{'OVERALL':<16} {total_rejected:>10} {total:>8} {overall_rate:>15.1f}%")
    print(f"JSON parse_ok: {total_parse_ok}/{total}  |  Elapsed: {elapsed:.1f}s ({elapsed/max(1,total):.2f}s/video)")
    print("=" * 72)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.vlm_model,
        "vlm_url": args.vlm_url,
        "video_dir": args.video_dir,
        "crop_box_xyxy": [RGB_X0, RGB_Y0, RGB_X1, RGB_Y1],
        "overall": {
            "rejected": total_rejected,
            "accepted": total - total_rejected,
            "total": total,
            "rejection_rate": round(total_rejected / max(1, total), 4),
            "parse_ok": total_parse_ok,
            "elapsed_s": round(elapsed, 2),
        },
        "by_category": summary_by_cat,
        "episodes": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved detailed results to {out_path}")


if __name__ == "__main__":
    main()
