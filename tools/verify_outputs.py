#!/usr/bin/env python3
"""Read-only decode checks and a visual preview for a completed evaluation run."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))

import av
from PIL import Image

from Pipeline.core.common import save_json
from Pipeline.core.media import inspect_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    report = json.loads((args.folder/"report.json").read_text(encoding="utf-8"))
    if report["status"] != "complete":
        raise ValueError("Evaluation is not complete")
    records = []
    for folder in sorted(p for p in args.folder.iterdir() if p.is_dir() and (p/"embed/embed.json").exists()):
        manifest = json.loads((folder/"embed/embed.json").read_text(encoding="utf-8"))
        source = manifest["video"]
        for relative in ("embed/watermarked.mp4","embed/comparison.mp4","reencoded.mp4",
                         "half_resolution.mp4","half_reencoded.mp4"):
            path = folder/relative
            info = inspect_video(path)
            with av.open(str(path)) as container:
                codec = container.streams.video[0].codec_context.name
            assert codec == "h264",(path,codec)
            assert info["frames"] == source["frames"],path
            assert abs(info["fps"]-source["fps"]) < .001,path
            assert abs(info["duration_seconds"]-source["duration_seconds"]) < .001,path
            if "comparison" in relative:
                expected = (source["width"]*2,source["height"])
            elif "half" in relative:
                expected = (max(2,source["width"]//4*2),max(2,source["height"]//4*2))
            else:
                expected = (source["width"],source["height"])
            assert (info["width"],info["height"]) == expected,(path,info)
            records.append({"path":str(path),"codec":codec,"frames":info["frames"],
                            "width":info["width"],"height":info["height"],"fps":info["fps"]})
        if len(records)==5:
            with av.open(str(folder/"embed/comparison.mp4")) as container:
                for i,frame in enumerate(container.decode(video=0)):
                    if i==50:
                        preview = Image.fromarray(frame.to_ndarray(format="rgb24"))
                        preview.thumbnail((1280,720))
                        preview.save(args.folder/"comparison_preview.png")
                        break
    assert len(records)==5*(report["input_count"]-report.get("ineligible_videos",0)),"Missing output videos"
    save_json(args.folder/"output_verification.json",{"status":"passed","verified_videos":len(records),"records":records})
    print(f"Verified {len(records)} output videos: codec, count, dimensions, rate, duration")


if __name__ == "__main__":
    main()
