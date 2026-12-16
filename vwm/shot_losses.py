"""对齐视频水印残差并计算帧间误差。"""
import torch

from .shot_v4 import align, estimate_flow


def temporal_losses(residual, flow, masks, fps, previous=None):
    if previous is not None:
        residual = torch.cat((previous[None], residual))
    if len(residual) < 2:
        return dict.fromkeys(("flow", "screen", "gain"), residual.sum() * 0)
    errors = []
    for prev, cur, delta, mask in zip(residual[:-1], residual[1:], flow, masks, strict=True):
        aligned, weight = align(prev[None], delta, mask)
        errors.append(((cur - aligned).square() * weight).sum() / (3 * weight.sum().clamp_min(1)))
    scale = (float(fps) / 30) ** 2
    rms = (residual.square().mean((1, 2, 3)) + 1e-12).sqrt()
    return dict(flow=torch.stack(errors).mean() * scale,
                screen=residual.diff(dim=0).square().mean() * scale,
                gain=rms.diff().square().mean() * scale)
