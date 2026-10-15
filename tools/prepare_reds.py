#!/usr/bin/env python3
"""Randomly sample REDS image sequences and encode reproducible H.264/24 FPS inputs."""
import argparse
from fractions import Fraction
import hashlib
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))

import numpy as np
from PIL import Image

from Pipeline.core.common import save_json
from Pipeline.core.media import VideoWriter,inspect_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=Path("/home/makomiki/DataSet/REDS dataset/test"))
    parser.add_argument("--output",type=Path,default=ROOT/"test_dataset/valid")
    parser.add_argument("--count",type=int,default=10)
    parser.add_argument("--seed",type=int,default=20261008)
    parser.add_argument("--crf",type=int,default=18)
    args = parser.parse_args()
    directories = sorted(p for p in args.source.iterdir() if p.is_dir())
    eligible = [(p,sorted(p.glob("*.png"))) for p in directories]
    eligible = [(p,images) for p,images in eligible if len(images)==100]
    if len(eligible)<args.count or args.count<1:
        raise ValueError(f"Need {args.count} sequences containing exactly 100 PNGs; found {len(eligible)}")
    chosen = random.Random(args.seed).sample(eligible,args.count)
    args.output.mkdir(parents=True,exist_ok=True)
    manifest_path = args.output/"reds_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Preserve existing sample manifest: {manifest_path}")
    manifest = {"source":str(args.source),"seed":args.seed,"count":args.count,
                "codec":"libx264","fps":24,"crf":args.crf,"status":"running","videos":[]}
    save_json(manifest_path,manifest)
    for folder,images in chosen:
        target = args.output/f"REDS_{folder.name}_24fps.mp4"
        if target.exists():
            raise FileExistsError(target)
        with Image.open(images[0]) as first:
            width,height = first.size
        info = {"width":width,"height":height,"rate":"24","time_base":"1/24000"}
        writer = VideoWriter(target,info,args.crf)
        frame_records = []
        try:
            for i,path in enumerate(images):
                with Image.open(path) as frame:
                    if frame.size != (width,height):
                        raise ValueError(f"Frame dimensions changed: {path}")
                    writer.write(np.array(frame.convert("RGB")),i*1000,Fraction(1,24000))
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream,"sha256").hexdigest()
                frame_records.append({"file":path.name,"sha256":digest})
        finally:
            writer.close()
        verified = inspect_video(target)
        if verified["frames"]!=100 or verified["fps"]!=24:
            raise RuntimeError(f"Encoded output verification failed: {target}")
        manifest["videos"].append({"sequence":folder.name,"output":str(target),
                                    "verified":verified,"source_frames":frame_records})
        save_json(manifest_path,manifest)
        print(f"prepared {target.name}: 100 frames, {width}x{height}, H.264 24 FPS",flush=True)
    manifest["status"] = "complete"
    save_json(manifest_path,manifest)


if __name__ == "__main__":
    main()
