#!/usr/bin/env python3
"""Merge shard scores_val_200_t7_s*.json into exact 200-ep scores_val_200_t7.json."""

import argparse
import json
import re
import time
from pathlib import Path


def count_log_stats(log_path: Path) -> dict:
    if not log_path.exists():
        return {}
    text = log_path.read_text(errors="replace")
    return {
        "verify_accept": len(re.findall(r"V2_VERIFY_STOP.*verdict=ACCEPT", text)),
        "verify_reject": len(re.findall(r"V2_VERIFY_STOP.*verdict=REJECT", text)),
        "fp_masked": len(re.findall(r"V2_FP_MASKED", text)),
        "landing_blocked": len(re.findall(r"V2_STAIR_LANDING_GUARD.*BLOCKED", text)),
        "landing_allowed": len(re.findall(r"V2_STAIR_LANDING_GUARD.*ALLOWED", text)),
        "dp7_calls": len(re.findall(r"\[DP7\] parse_intrafloor_response:", text)),
        "dp7_parse_failed": len(re.findall(r"\[DP7\].*parse_failed", text)),
        "dp8_calls": len(re.findall(r"\[DP8\] parse_interfloor_response:", text)),
        "dp8_parse_failed": len(re.findall(r"\[DP8\].*parse_failed", text)),
        "som_calls": len(re.findall(r"\[V2_SOM_PLANNER\]", text)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--split", default="val_200_t7")
    p.add_argument("--num-shards", type=int, default=4)
    args = p.parse_args()

    rdir = Path(args.run_dir).resolve()
    total_eps = 0
    weighted_sr = 0.0
    weighted_spl = 0.0
    weighted_dtg = 0.0
    shards_info = {}
    agg_stats = {}
    v2_flags = {}

    for i in range(args.num_shards):
        sname = f"{args.split}_s{i}"
        sp = rdir / f"scores_{sname}.json"
        if not sp.exists():
            raise FileNotFoundError(f"Missing shard score file: {sp}")
        d = json.loads(sp.read_text())
        if not v2_flags and d.get("v2_flags"):
            v2_flags = d["v2_flags"]
        m = d.get("metrics", {})
        n = int(m.get("num_episodes", 0))
        sr = float(m.get("success", 0.0))
        spl = float(m.get("spl", 0.0))
        dtg = float(m.get("distance_to_goal", 0.0))
        total_eps += n
        weighted_sr += sr * n
        weighted_spl += spl * n
        weighted_dtg += dtg * n

        lstats = count_log_stats(rdir / f"{sname}.log")
        for k, v in lstats.items():
            agg_stats[k] = agg_stats.get(k, 0) + v
        shards_info[sname] = {"metrics": m, "v2_stats": lstats}

    merged_metrics = {
        "success": round(weighted_sr / max(1, total_eps), 6),
        "spl": round(weighted_spl / max(1, total_eps), 6),
        "distance_to_goal": round(weighted_dtg / max(1, total_eps), 6),
        "num_episodes": total_eps,
        "num_successes": round(weighted_sr, 2),
    }

    # Merge telemetry jsonl files cleanly
    merged_tel = rdir / f"telemetry_{args.split}.jsonl"
    with open(merged_tel, "w") as out_f:
        for i in range(args.num_shards):
            tf = rdir / f"telemetry_{args.split}_s{i}.jsonl"
            if tf.exists():
                out_f.write(tf.read_text())

    out_payload = {
        "harness": str(rdir / "harness"),
        "split": args.split,
        "v2_flags": v2_flags,
        "metrics": merged_metrics,
        "v2_telemetry_summary": agg_stats,
        "shards": shards_info,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out_path = rdir / f"scores_{args.split}.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"Merged {args.num_shards} shards ({total_eps} eps) -> {out_path}")
    print(json.dumps(merged_metrics, indent=2))
    print("V2 telemetry summary:", json.dumps(agg_stats, indent=2))


if __name__ == "__main__":
    main()
