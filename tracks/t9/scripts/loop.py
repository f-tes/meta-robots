#!/usr/bin/env python3
"""
loop.py — Track 9 (ASCENT v2) automated proposer-evaluator loop.

Fixes over T8:
  1. Split-isolated `scores_{split}.json` (never overwrites val_30 with val_200 or tier1).
  2. Strict `^candidate_\d+$` regex (ignores non-numeric run folders like candidate_base_ascent).
  3. Tier 1 5-episode `TARGET_SCENES` gate: evaluates TARGET_SCENES from harness/meta.py
     on up to 5 episodes first before committing to the full search split.
  4. Portable repo paths (works in /workspace/meta-robots with /venv/habitat_clean).
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
META_HARNESS_DIR = REPO_ROOT / "tracks/t9"
RUNS_DIR = META_HARNESS_DIR / "runs"
SCRIPTS_DIR = META_HARNESS_DIR / "scripts"
HABITAT_PYTHON = os.environ.get("HABITAT_PYTHON", "/venv/habitat_clean/bin/python")
SEARCH_LOG = RUNS_DIR / "search_log.jsonl"

CANDIDATE_RE = re.compile(r"^candidate_(\d+)$")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val_30_t7")
    p.add_argument("--max-candidates", type=int, default=50)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--propose-retries", type=int, default=3)
    p.add_argument("--promo-split", default="val_200_t7")
    p.add_argument("--promo-threshold", type=float, default=0.05)
    p.add_argument("--tier1-max-eps", type=int, default=5, help="Max episodes for Tier 1 TARGET_SCENES gate")
    p.add_argument("--tier1-min-sr", type=float, default=0.20, help="Min SR on Tier 1 gate to advance to full split")
    p.add_argument("--skip-tier1", action="store_true", help="Bypass Tier 1 5-ep TARGET_SCENES gate")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def get_existing_candidates() -> List[Path]:
    """Strict `^candidate_\d+$` enumeration sorted numerically."""
    if not RUNS_DIR.exists():
        return []
    matched = []
    for d in RUNS_DIR.iterdir():
        if not d.is_dir():
            continue
        m = CANDIDATE_RE.match(d.name)
        if m:
            matched.append((int(m.group(1)), d))
    matched.sort(key=lambda pair: pair[0])
    return [d for _, d in matched]


def has_harness(cdir: Path) -> bool:
    return (cdir / "harness" / "__init__.py").exists()


def read_target_scenes(cdir: Path) -> List[str]:
    meta_path = cdir / "harness" / "meta.py"
    if not meta_path.exists():
        return []
    text = meta_path.read_text()
    m = re.search(r"^TARGET_SCENES\s*=\s*(\[.*?\])", text, re.DOTALL | re.MULTILINE)
    if not m:
        return []
    try:
        vals = ast.literal_eval(m.group(1))
        return [str(v).strip() for v in vals if str(v).strip()]
    except Exception:
        return []


def get_sr(cdir: Path, split: str, min_episodes: int = 1) -> Optional[float]:
    """Read split-isolated `scores_{split}.json` strictly."""
    scores_path = cdir / f"scores_{split}.json"
    if not scores_path.exists():
        return None
    try:
        d = json.loads(scores_path.read_text())
        m = d.get("metrics", {})
        if m.get("parse_error"):
            return None
        if int(m.get("num_episodes", 0)) < min_episodes:
            return None
        if "success" in m:
            return float(m["success"])
    except Exception:
        pass
    return None


def run_step(cmd: list, label: str) -> bool:
    print(f"\n{'='*60}\n  {label}\n  {' '.join(cmd)}\n{'='*60}", flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    ok = subprocess.run(cmd, env=env).returncode == 0
    if not ok:
        print(f"\n[loop] FAILED: {label}")
    return ok


def log_result(entry: dict):
    SEARCH_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(SEARCH_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"\n[loop] Logged: {entry}")


def _update_hypothesis_outcome(cdir: Path, sr: Optional[float], best_sr_before: float, status: str):
    db_path = META_HARNESS_DIR / "hypothesis_db.json"
    if not db_path.exists():
        return
    try:
        db = json.loads(db_path.read_text())
    except Exception:
        return
    if not isinstance(db, dict):
        db = {}
    outcome = {
        "confirmed": (sr is not None and sr > best_sr_before),
        "actual_outcome": status,
        "actual_sr_delta": (round(sr - best_sr_before, 4) if sr is not None else None),
    }
    db.setdefault(cdir.name, {}).update(outcome)
    db_path.write_text(json.dumps(db, indent=2))


def run_tier1_gate(cdir: Path, base_split: str, max_eps: int, min_sr: float) -> bool:
    """Fast 5-episode TARGET_SCENES gate before full split eval."""
    target_scenes = read_target_scenes(cdir)
    if not target_scenes:
        print(f"[loop] Tier 1: no TARGET_SCENES in {cdir.name}/harness/meta.py — skipping gate.")
        return True

    tier1_split = f"tier1_{cdir.name}"
    ok = run_step(
        [
            HABITAT_PYTHON,
            str(SCRIPTS_DIR / "run_eval.py"),
            "--candidate", str(cdir),
            "--split", base_split,
            "--tier1-scenes", ",".join(target_scenes),
            "--tier1-max-eps", str(max_eps),
        ],
        f"Tier 1 Gate ({max_eps} eps on {target_scenes}): {cdir.name}",
    )
    if not ok:
        print(f"[loop] Tier 1 gate crashed for {cdir.name} — rejecting candidate.")
        return False

    t1_sr = get_sr(cdir, split=tier1_split, min_episodes=1)
    print(f"[loop] Tier 1 result for {cdir.name}: SR={t1_sr} (threshold={min_sr:.2f})")
    passed = t1_sr is not None and t1_sr >= min_sr
    log_result({
        "candidate": cdir.name,
        "split": tier1_split,
        "tier1_scenes": target_scenes,
        "tier1_sr": t1_sr,
        "tier1_passed": passed,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    return passed


def run_promotion_eval(cdir: Path, promo_split: str, search_sr: float):
    promo_scores = cdir / f"scores_{promo_split}.json"
    if promo_scores.exists():
        print(f"[loop] Promotion eval already exists: {promo_scores}")
        return
    ok = run_step(
        [HABITAT_PYTHON, str(SCRIPTS_DIR / "run_eval.py"), "--candidate", str(cdir), "--split", promo_split],
        f"Promotion eval: {cdir.name} on {promo_split}",
    )
    promo_sr = get_sr(cdir, split=promo_split, min_episodes=10) if ok else None
    log_result({
        "candidate": cdir.name,
        "split": promo_split,
        "search_sr": search_sr,
        "promo_sr": promo_sr,
        "status": "promo_ok" if ok else "promo_failed",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })


def main():
    args = parse_args()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'#'*60}")
    print(f"  ASCENT Track 9 (v2) Search Loop")
    print(f"  split={args.split}  promo_split={args.promo_split}  tier1={not args.skip_tier1}({args.tier1_max_eps} eps)")
    print(f"  max_candidates={args.max_candidates}  patience={args.patience}")
    print(f"{'#'*60}\n")

    best_sr = 0.0
    promo_baseline_sr = None
    no_improve_count = 0

    for cdir in get_existing_candidates():
        sr = get_sr(cdir, split=args.split, min_episodes=10)
        if sr is not None:
            best_sr = max(best_sr, sr)
            print(f"[loop] Existing result: {cdir.name} ({args.split}) SR={sr:.3f}")
            if cdir.name == "candidate_0":
                promo_baseline_sr = sr

    # Backfill unevaluated candidates on args.split
    unevaluated = [
        c for c in get_existing_candidates()
        if has_harness(c) and not (c / f"scores_{args.split}.json").exists()
    ]
    for cdir in unevaluated:
        if not run_step([HABITAT_PYTHON, str(SCRIPTS_DIR / "validate_harness.py"), str(cdir)], f"Validate {cdir.name}"):
            continue
        if args.dry_run:
            continue
        if run_step([HABITAT_PYTHON, str(SCRIPTS_DIR / "run_eval.py"), "--candidate", str(cdir), "--split", args.split],
                    f"Eval {cdir.name} (backfill)"):
            sr = get_sr(cdir, split=args.split, min_episodes=10)
            if sr is not None:
                best_sr = max(best_sr, sr)
                if cdir.name == "candidate_0" and promo_baseline_sr is None:
                    promo_baseline_sr = sr
                log_result({"candidate": cdir.name, "split": args.split, "sr": sr, "best_sr": best_sr, "status": "backfill",
                            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")})

    for iteration in range(1, args.max_candidates + 1):
        t_iter = time.time()
        print(f"\n{'#'*60}\n  Iteration {iteration}/{args.max_candidates}  best_SR={best_sr:.3f}  no_improve={no_improve_count}/{args.patience}\n{'#'*60}")

        propose_ok = False
        for attempt in range(1, args.propose_retries + 1):
            if run_step([HABITAT_PYTHON, str(SCRIPTS_DIR / "propose.py"), "--split", args.split],
                        f"Propose next candidate (attempt {attempt}/{args.propose_retries})"):
                propose_ok = True
                break
            time.sleep(5)
        if not propose_ok:
            log_result({"iteration": iteration, "status": "propose_failed", "best_sr": best_sr,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")})
            continue

        candidates = get_existing_candidates()
        if not candidates:
            continue
        new_cdir = candidates[-1]

        if args.dry_run:
            print(f"[loop] --dry-run: proposed {new_cdir.name}, stopping.")
            break

        if not run_step([HABITAT_PYTHON, str(SCRIPTS_DIR / "validate_harness.py"), str(new_cdir)], f"Validate {new_cdir.name}"):
            no_improve_count += 1
            _update_hypothesis_outcome(new_cdir, None, best_sr, "validation_failed")
            if no_improve_count >= args.patience:
                break
            continue

        # Tier 1 5-ep TARGET_SCENES gate
        if not args.skip_tier1:
            if not run_tier1_gate(new_cdir, args.split, args.tier1_max_eps, args.tier1_min_sr):
                no_improve_count += 1
                _update_hypothesis_outcome(new_cdir, None, best_sr, "tier1_rejected")
                if no_improve_count >= args.patience:
                    break
                continue

        if not run_step([HABITAT_PYTHON, str(SCRIPTS_DIR / "run_eval.py"), "--candidate", str(new_cdir), "--split", args.split],
                        f"Eval {new_cdir.name} on {args.split}"):
            no_improve_count += 1
            _update_hypothesis_outcome(new_cdir, None, best_sr, "eval_failed")
            if no_improve_count >= args.patience:
                break
            continue

        sr = get_sr(new_cdir, split=args.split, min_episodes=10)
        best_sr_before = best_sr
        if sr is None:
            status = "parse_error"
            no_improve_count += 1
        elif sr > best_sr:
            best_sr = sr
            no_improve_count = 0
            status = "improved"
            if promo_baseline_sr is not None and (sr - promo_baseline_sr) >= args.promo_threshold:
                run_promotion_eval(new_cdir, args.promo_split, sr)
        else:
            status = "no_improvement"
            no_improve_count += 1

        _update_hypothesis_outcome(new_cdir, sr, best_sr_before, status)
        log_result({
            "candidate": new_cdir.name,
            "split": args.split,
            "sr": sr,
            "best_sr": best_sr,
            "status": status,
            "elapsed_s": round(time.time() - t_iter),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        if no_improve_count >= args.patience:
            print(f"[loop] Patience ({args.patience}) exhausted. Stopping.")
            break


if __name__ == "__main__":
    main()
