#!/usr/bin/env python3
"""Score existing encoded artifacts under the payload-only metric, no re-embedding."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))
import numpy as np

from Pipeline.core.common import save_json
from Pipeline.core.media import frames
from Pipeline.core.model_runtime import Runtime
from Pipeline.core.payload_metrics import measure,combine
from Pipeline.core.protocol import Protocol
from Pipeline.tests.summarize_video_evaluation import summarize


def measure_video(path,assignments,secret,runtime,protocol):
    rows,batch,features = [],[],[]
    unit_index = 0
    for index,(array,_,_) in enumerate(frames(path)):
        if unit_index >= len(assignments):
            break
        unit = assignments[unit_index]
        if index < unit["start"]:
            continue
        batch.append(array)
        if len(batch)==runtime.cfg["model"]["chunk_frames"] or index+1==unit["end"]:
            features.append(runtime.features(np.stack(batch)))
            batch = []
        if index+1==unit["end"]:
            logits = runtime.aggregate(np.concatenate(features))
            fragment = secret[unit["packet_index"]*304:(unit["packet_index"]+1)*304]
            rows.append(measure(logits,fragment,protocol))
            features = []
            unit_index += 1
    if unit_index != len(assignments):
        raise ValueError("Video ended before all known embedding windows were decoded")
    return combine(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--device",default="cuda",choices=["cpu","cuda","auto"])
    args = parser.parse_args()
    report_path = args.folder/"report.json"
    previous = json.loads(report_path.read_text(encoding="utf-8"))
    if previous["status"] not in ("complete","failed"):
        raise ValueError("Wait for the existing evaluation to finish")
    backup = args.folder/"diagnostics_before_payload_metric.json"
    if not backup.exists():
        shutil.copy2(report_path,backup)
    cfg = copy.deepcopy(previous["config"])
    cfg["model"]["device"] = args.device
    runtime = Runtime(cfg)
    protocol = Protocol(cfg["protocol"]["magic"])
    result = {"status":"running","config":cfg,"input_count":previous["input_count"],
              "ineligible_videos":previous.get("ineligible_videos",0),"metric":"payload_bits_after_rs_or_raw_fallback",
              "videos":[],"summary":{}}
    for index,video in enumerate(previous["videos"]):
        folder = args.folder/f"{index:03d}_{Path(video['source']).stem}"
        row = {"source":video["source"],"status":video["status"],"attacks":{}}
        for key in ("shots","eligible_units","reason"):
            if key in video: row[key] = video[key]
        result["videos"].append(row)
        if video["status"]=="ineligible":
            continue
        manifest = json.loads((folder/"embed/embed.json").read_text(encoding="utf-8"))
        if (folder/"expected.bits.txt").exists():
            secret = (folder/"expected.bits.txt").read_text(encoding="ascii")
        else:
            testing = cfg["testing"]
            kwargs = {"bits":testing["bits"]} if testing["bits"] is not None else {"text":testing["text"],"encoding":testing["encoding"]}
            secret,_,_ = protocol.pack(**kwargs)
        if len(secret)!=manifest["secret_bit_length"]:
            raise ValueError("Expected secret length differs from embedded manifest")
        for name,relative in (("encoded","embed/watermarked.mp4"),("reencoded","reencoded.mp4"),
                              ("half_resolution","half_resolution.mp4"),("half_reencoded","half_reencoded.mp4")):
            print(f"payload score {Path(video['source']).name} {name}",flush=True)
            row["attacks"][name] = measure_video(folder/relative,manifest["assignments"],secret,runtime,protocol)
        save_json(args.folder/"payload_progress.json",result)
    for name in ("encoded","reencoded","half_resolution","half_reencoded"):
        result["summary"][name] = combine([v["attacks"][name] for v in result["videos"] if name in v["attacks"]])
    result["status"] = "complete"
    save_json(report_path,result)
    summarize(args.folder)
