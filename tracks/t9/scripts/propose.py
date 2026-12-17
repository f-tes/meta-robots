#!/usr/bin/env python3
"""
propose.py — Two-phase Proposer for Track 9 (ASCENT v2).

Fixes over T8:
  - Strict `^candidate_\d+$` regex everywhere.
  - Split-isolated `scores_{split}.json` lookup.
  - Read-only Opus Phase 1 (`--model claude-opus-4-6 --allowedTools Read,Grep,Glob`)
    for deep diagnosis and hypothesis ranking without mutating files.
  - Sonnet Phase 2 (`--model claude-sonnet-4-6`) for surgical harness editing.
  - Portable paths rooted at /workspace/meta-robots.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
META_HARNESS_DIR = REPO_ROOT / "tracks/t9"
RUNS_DIR = META_HARNESS_DIR / "runs"
BASELINE_HARNESS_DIR = META_HARNESS_DIR / "track9_harness"
CLAUDE_BIN = os.environ.get("CLAUDE_BIN", "claude")

PHASE1_MODEL = os.environ.get("T9_PHASE1_MODEL", "claude-opus-4-6")
PHASE2_MODEL = os.environ.get("T9_PHASE2_MODEL", "claude-sonnet-4-6")

HYPOTHESIS_DB = META_HARNESS_DIR / "hypothesis_db.json"
CLUSTER_DB = META_HARNESS_DIR / "cluster_db.json"
ANALYSIS_DB = META_HARNESS_DIR / "analysis_db.json"

CANDIDATE_RE = re.compile(r"^candidate_(\d+)$")
MIXIN_FILES = ["patch.py", "stair.py", "frontier.py", "llm.py", "floor.py", "hooks.py", "dps.py"]


def load_json_safe(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        print(f"[warn] Could not parse {path}: {exc}")
        return default


def get_candidates() -> List[Path]:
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


def read_split_score(cdir: Path, split: str) -> Optional[dict]:
    sp = cdir / f"scores_{split}.json"
    if not sp.exists():
        return None
    return load_json_safe(sp, None)


def get_best_candidate(candidates: List[Path], split: str) -> Optional[Path]:
    best_sr = -1.0
    best_cdir = None
    for cdir in candidates:
        d = read_split_score(cdir, split)
        if not d:
            continue
        sr = d.get("metrics", {}).get("success", -1)
        if sr is not None and float(sr) > best_sr:
            best_sr = float(sr)
            best_cdir = cdir
    return best_cdir


def build_history_table(candidates: List[Path], best_harness_dir: Path, split: str) -> str:
    lines = []
    for cdir in candidates:
        d = read_split_score(cdir, split)
        sr_str = "no scores"
        if d:
            m = d.get("metrics", {})
            if m.get("parse_error"):
                sr_str = "parse_error"
            else:
                sr_str = f"SR={m.get('success', '?')} ({m.get('num_episodes', '?')} eps)"
        hd = cdir / "harness"
        incumbent = "  ★ INCUMBENT BEST" if (hd.exists() and hd.resolve() == best_harness_dir.resolve()) else ""
        lines.append(f"  {cdir.name}: {sr_str}{incumbent}")
    return "\n".join(lines) or "  (none)"


def build_phase1_prompt(
    candidates: List[Path],
    analysis_db: dict,
    cluster_db: dict,
    hypothesis_db: dict,
    next_n: int,
    split: str,
) -> str:
    best_cdir = get_best_candidate(candidates, split)
    best_dir = (best_cdir / "harness") if best_cdir else BASELINE_HARNESS_DIR
    history_table = build_history_table(candidates, best_dir, split)

    clusters_str = "\n".join(
        f"  [{c.get('priority','?')}] {c.get('id','?')} scenes={c.get('scenes',[])} "
        f"gain={c.get('sr_gain_if_fixed','?')} | {c.get('highest_leverage_untested','?')}"
        for c in cluster_db.get("clusters", [])
    ) or "  (none yet)"

    tried = "\n".join(
        f"  {cn}: target={h.get('target_failure_class','?')} file={h.get('target_file','?')} -> {h.get('actual_outcome','pending')}"
        for cn, h in hypothesis_db.items()
        if isinstance(h, dict)
    ) or "  (none yet)"

    return f"""You are the Phase 1 READ-ONLY DIAGNOSTIC PROPOSER (Opus) for ASCENT Track 9 (v2).
You have read-only tools (Read, Grep, Glob) to inspect {REPO_ROOT}/ascent/ and {RUNS_DIR}/ — DO NOT edit any files.

SPLIT: {split}
CANDIDATE HISTORY:
{history_table}

FAILURE CLUSTERS:
{clusters_str}

HYPOTHESES TRIED:
{tried}

YOUR TASK: Diagnose the highest-leverage remaining failure mode and propose candidate_{next_n}.
Output ONLY a valid JSON object matching:
{{
  "ranked_hypotheses": [
    {{
      "rank": 1,
      "target_failure_class": "<failure class>",
      "target_scenes": ["<scene_id>", ...],
      "target_file": "<patch.py|stair.py|frontier.py|llm.py|floor.py|hooks.py|dps.py>",
      "hypothesis": "<mechanistic root cause>",
      "proposed_change": "<exact function and logic change>",
      "why_this_will_work": "<evidence from logs/code>",
      "why_alternatives_rejected": "<why other levers are inferior>",
      "falsifiability_check": "<exact log line expected>",
      "predicted_sr_delta": 0.05
    }}
  ]
}}
"""


def build_phase2_prompt(
    candidates: List[Path], next_n: int, hypothesis: dict, best_harness_dir: Path, split: str
) -> str:
    cdir = RUNS_DIR / f"candidate_{next_n}"
    target_file = hypothesis.get("target_file", "patch.py")
    incumbent_content = ""
    incumbent_path = best_harness_dir / target_file
    if incumbent_path.exists():
        incumbent_content = incumbent_path.read_text()

    return f"""You are the Phase 2 IMPLEMENTER (Sonnet) for ASCENT Track 9 (v2).

SELECTED HYPOTHESIS (from Opus Phase 1):
{json.dumps(hypothesis, indent=2)}

OUTPUT DIRECTORY: {cdir}/harness/
INCUMBENT HARNESS: {best_harness_dir}/

INCUMBENT {target_file}:
```python
{incumbent_content}
```

INSTRUCTIONS:
1. Write {cdir}/harness/meta.py with TARGET_FAILURE_CLASSES, TARGET_SCENES, HYPOTHESIS, MECHANISM,
   PREDICTED_CHANGE, PREDICTED_SR_DELTA, WHY_ALTERNATIVES_REJECTED, WHY_THIS_WILL_WORK, FALSIFIABILITY_CHECK.
2. Write {cdir}/harness/{target_file} implementing ONLY the hypothesis above while preserving all existing v2 fixes.
3. Copy all unchanged files from {best_harness_dir}/ (__init__.py and unchanged mixins) into {cdir}/harness/.
4. Class in __init__.py MUST remain Track9Harness with all 32 methods intact.
5. Never hardcode scene IDs or episode IDs in policy logic.

When done, output: HARNESS_WRITTEN: {cdir}/harness/
"""


def call_phase1_opus(prompt: str) -> Optional[dict]:
    """Read-only Opus Phase 1 diagnosis."""
    cmd = [
        CLAUDE_BIN,
        "--print",
        "--model", PHASE1_MODEL,
        "--output-format", "text",
        "--allowedTools", "Read,Grep,Glob",
    ]
    try:
        result = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=900)
    except subprocess.TimeoutExpired:
        print("[propose] Phase 1 (Opus) timed out.")
        return None
    if result.returncode != 0:
        print(f"[propose] Phase 1 (Opus) exited {result.returncode}: {result.stderr[:300]}")
        return None

    output = result.stdout.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", output, re.DOTALL)
    json_str = m.group(1).strip() if m else (re.search(r"(\{.*\})", output, re.DOTALL).group(1) if "{" in output else output)
    try:
        data = json.loads(json_str)
    except Exception as exc:
        print(f"[propose] Phase 1 JSON parse error: {exc}")
        return None
    return data if "ranked_hypotheses" in data else None


def _harness_valid(harness_dir: Path) -> bool:
    init = harness_dir / "__init__.py"
    return init.exists() and "Track9Harness" in init.read_text()


def call_phase2_sonnet(prompt: str, cdir: Path) -> bool:
    """Sonnet Phase 2 surgical harness implementation."""
    cdir.mkdir(parents=True, exist_ok=True)
    harness_dir = cdir / "harness"
    for attempt in range(1, 4):
        print(f"[propose] Phase 2 (Sonnet {PHASE2_MODEL}) attempt {attempt}/3...")
        proc = subprocess.Popen(
            [
                CLAUDE_BIN,
                "--print",
                "--model", PHASE2_MODEL,
                "--output-format", "text",
                "--dangerously-skip-permissions",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(REPO_ROOT),
            start_new_session=True,
        )
        try:
            proc.communicate(input=prompt, timeout=1200)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.kill()
            proc.wait()
            if _harness_valid(harness_dir):
                return True
            continue
        if proc.returncode == 0 and _harness_valid(harness_dir):
            return True
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val_30_t7")
    args = p.parse_args()

    candidates = get_candidates()
    best_cdir = get_best_candidate(candidates, args.split)
    best_harness_dir = (best_cdir / "harness") if best_cdir else BASELINE_HARNESS_DIR

    valid = [c for c in candidates if has_harness(c)]
    next_n = (int(CANDIDATE_RE.match(valid[-1].name).group(1)) + 1) if valid else 1

    print(f"[propose] Proposing candidate_{next_n} (Phase 1={PHASE1_MODEL} [read-only], Phase 2={PHASE2_MODEL})")
    print(f"[propose] Incumbent: {best_harness_dir}")

    analysis_db = load_json_safe(ANALYSIS_DB, {})
    cluster_db = load_json_safe(CLUSTER_DB, {})
    hypothesis_db = load_json_safe(HYPOTHESIS_DB, {})

    p1_prompt = build_phase1_prompt(candidates, analysis_db, cluster_db, hypothesis_db, next_n, args.split)
    proposal = None
    for attempt in range(1, 4):
        print(f"[propose] Phase 1 (Opus) attempt {attempt}/3...")
        proposal = call_phase1_opus(p1_prompt)
        if proposal:
            break
    if not proposal:
        print("[propose] Phase 1 failed after 3 attempts.")
        sys.exit(1)

    hypothesis = proposal["ranked_hypotheses"][0]
    hypothesis_db[f"candidate_{next_n}"] = hypothesis
    HYPOTHESIS_DB.parent.mkdir(parents=True, exist_ok=True)
    HYPOTHESIS_DB.write_text(json.dumps(hypothesis_db, indent=2))

    cdir = RUNS_DIR / f"candidate_{next_n}"
    p2_prompt = build_phase2_prompt(candidates, next_n, hypothesis, best_harness_dir, args.split)
    if not call_phase2_sonnet(p2_prompt, cdir):
        print(f"[propose] Phase 2 failed for candidate_{next_n}.")
        sys.exit(1)
    print(f"[propose] Done: {cdir}/harness/")


if __name__ == "__main__":
    main()
