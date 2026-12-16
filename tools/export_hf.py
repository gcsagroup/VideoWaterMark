"""将公开的 V4 检查点导出为不含训练目录的推理文件。"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def export(source, destination):
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    config = {k: checkpoint["config"][k] for k in (
        "protocol", "payload", "height", "flow_height", "min_psnr", "fade_seconds",
        "texture_floor", "chunk", "mixed_precision")}
    weights = {k: v.contiguous() for k, v in checkpoint["model"].items()}
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    save_file(weights, str(destination), metadata={
        "config": json.dumps(config, sort_keys=True), "source_sha256": digest,
        "epoch": str(checkpoint["epoch"]), "format": "pt"})
    verified = load_file(str(destination))
    if weights.keys() != verified.keys() or not all(
        t.dtype == verified[k].dtype and torch.equal(t, verified[k]) for k, t in weights.items()
    ):
        raise RuntimeError("导出前后的权重不一致")
    print(f"已校验 {len(weights)} 个张量，共 {sum(t.numel() for t in weights.values())} 个参数")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.source, args.destination)
