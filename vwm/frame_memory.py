"""推理时仅在支持 BF16 的 CUDA 设备上使用混合精度。"""
from contextlib import nullcontext

import torch


def network_autocast(model):
    device = next(model.parameters()).device
    if device.type == "cuda" and model.config.get("mixed_precision") == "bf16":
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported():
                return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def release_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
