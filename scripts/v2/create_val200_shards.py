#!/usr/bin/env python3
"""Split val_200_t7 (20 scenes x 10 eps = 200 eps) into K non-overlapping shards."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = REPO_ROOT / "data/datasets/objectnav/hm3d/v1"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val_200_t7")
    p.add_argument("--num-shards", type=int, default=4)
    args = p.parse_args()

    src_dir = BASE_DIR / args.split
    src_content = src_dir / "content"
    src_top = src_dir / f"{args.split}.json.gz"
    if not src_content.exists() or not src_top.exists():
        raise FileNotFoundError(f"Source split missing: {src_dir}")

    scene_files = sorted(src_content.glob("*.json.gz"))
    print(f"Found {len(scene_files)} scene files in {args.split}")

    # Round-robin scene assignment balances hard/easy scenes evenly across shards
    buckets = [[] for _ in range(args.num_shards)]
    for i, sf in enumerate(scene_files):
        buckets[i % args.num_shards].append(sf)

    total_eps = 0
    for s_idx, files in enumerate(buckets):
        sname = f"{args.split}_s{s_idx}"
        out_dir = BASE_DIR / sname
        out_content = out_dir / "content"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_content.mkdir(parents=True)

        shard_eps = 0
        scene_names = []
        for sf in files:
            shutil.copy2(sf, out_content / sf.name)
            with gzip.open(sf, "rt") as f:
                shard_eps += len(json.load(f).get("episodes", []))
            scene_names.append(sf.name.replace(".json.gz", ""))

        shutil.copy2(src_top, out_dir / f"{sname}.json.gz")
        total_eps += shard_eps
        print(f"  {sname}: {len(files)} scenes, {shard_eps} eps -> {scene_names}")

    print(f"Total episodes across {args.num_shards} shards: {total_eps}")
    assert total_eps == 200, f"Expected 200 episodes, got {total_eps}"


if __name__ == "__main__":
    main()
