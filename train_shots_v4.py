"""依据公开损失公式实现单步反向传播，供 CPU 回归验证。"""
import random

import torch
from torch.nn import functional as F

from train_shots import normalized
from vwm.attacks import codec_roundtrip, resize_video
from vwm.shot_losses import estimate_flow, temporal_losses
from vwm.shot_v4 import embed, extract


def train_one(model, optimizer, frames, bits, fps, epoch, args, curriculum, flow=None):
    if flow is None:
        flow = estimate_flow(frames, args.flow_height)
    optimizer.zero_grad(set_to_none=True)
    marked = embed(model, frames, bits, fps, flow)
    residual = marked - normalized(frames).to(marked.device)
    temporal = temporal_losses(residual, *flow, fps)
    mse = residual.square().mean()
    low = torch.stack([F.avg_pool2d(residual, n).square().mean() for n in (8, 16, 32)]).mean()
    gray = normalized(frames).to(marked.device).mean(1, keepdim=True)
    flat = (1 - 20 * (gray - F.avg_pool2d(gray, 5, 1, 2)).abs()).clamp_min(0)
    quality = (0.03 * mse + 0.15 * low + 0.03 * (flat * residual.square()).mean()
               + 0.10 * temporal["flow"] + 0.002 * temporal["screen"] + 0.02 * temporal["gain"])

    received = marked[None]
    scale, crf = 1., None
    if curriculum.stage >= 2 and random.random() < 0.5:
        scale = random.choice([0.5, 0.75])
        received = resize_video(received, scale)
    quantized = (received.detach() * 255).round() / 255
    if curriculum.stage in (1, 3) and random.random() < 0.5:
        crf = random.choice([18, 23, 28])
        quantized = codec_roundtrip(quantized, crf, fps)
    # 前向通过真实编码器，反向通过直通估计传播梯度。
    logits = extract(model, (received + (quantized - received).detach())[0])
    target = bits.float().to(logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    loss = bce + curriculum.quality * quality / (10 ** (-args.min_psnr / 10))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=loss.item(), bce=bce.item(), grad_norm=norm.item(),
                accuracy=((logits > 0) == target.bool()).float().mean().item()), dict(scale=scale, crf=crf)
