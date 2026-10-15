#!/usr/bin/env python3
"""Explicit small CPU integration check; synthetic media, not a quality benchmark."""
import argparse
from fractions import Fraction
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))

import numpy as np
import torch

from Pipeline.core.common import load_config,new_run,save_json
from Pipeline.core.media import VideoWriter
from Pipeline.core.model_runtime import Runtime
from Pipeline.tests.video_evaluation import run_evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    cfg = load_config()
    cfg["model"]["device"] = "cpu"
    cfg["embedding"].update(min_frames=12,max_frames=12,repeat_message=False)
    cfg["extraction"].update(window_lengths=[12],stride_frames=6,boundary_offsets=[-2,2])
    cfg["testing"].update(bits="101010"*60+"000",negative_control=True)
    dest = args.output or new_run(cfg["output"]["folder"],"synthetic_smoke")
    dest.mkdir(parents=True,exist_ok=True)
    source = dest/"synthetic.mp4"
    info = {"width":128,"height":72,"rate":"24","time_base":"1/24000"}
    writer = VideoWriter(source,info,0)
    rng = np.random.default_rng(15)
    texture = rng.integers(0,80,(72,128,3),dtype=np.uint8)
    original = []
    for i in range(24):
        array = texture+(10 if i<12 else 170)
        writer.write(array,i*1000,Fraction(1,24000))
        if i<12: original.append(array)
    writer.close()
    runtime = Runtime(cfg)
    # Verify the runtime adapter against the training whole-shot function.
    from Pipeline.core.protocol import Protocol
    from vwm.shot_v4 import embed
    arrays = np.stack(original)
    _,_,coded = Protocol().pack(bits="10101000100")
    optimized = runtime.embed(arrays,coded[0],24,dest)
    bits = torch.tensor(np.unpackbits(np.frombuffer(coded[0],dtype=np.uint8)).copy()).float()
    with torch.inference_mode():
        expected = embed(runtime.model,torch.from_numpy(arrays.copy()).permute(0,3,1,2).float()/255,bits,24)
        expected = (expected.clamp(0,1).permute(0,2,3,1)*255).round().byte().numpy()
    difference = np.abs(optimized.astype(np.int16)-expected.astype(np.int16))
    parity = {"max_8bit_difference":int(difference.max()),"changed_values":int(np.count_nonzero(difference))}
    save_json(dest/"embedding_parity.json",parity)
    assert difference.max() == 0, parity
    report = run_evaluation(cfg,runtime,dest,[source])
    assert report["status"] == "complete",report
    print(f"Synthetic integration completed: {dest}; recovery metrics are NOT real-video validation",flush=True)


if __name__ == "__main__":
    main()
