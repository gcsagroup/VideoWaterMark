#!/usr/bin/env python3
"""Inspect shot counts/capacity without loading model weights."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))

from Pipeline.core.common import load_config,save_json
from Pipeline.core.engine import analyze


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pattern",default="*.mp4")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    cfg = load_config()
    result = []
    for source in sorted(Path(cfg["testing"]["valid_folder"]).glob(args.pattern)):
        item = analyze(source,cfg)
        result.append(item)
        v = item["video"]
        print(f"{source.name}: {v['width']}x{v['height']}, {v['frames']} frames, {v['fps']:.3f} FPS; "
              f"shots={item['shots']}; units={item['capacity']['eligible_units']}; "
              f"secret_bits={item['capacity']['maximum_unique_secret_bits']}",flush=True)
    save_json(args.output,result)
