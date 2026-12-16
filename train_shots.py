"""按全片段的残差计算质量指标。"""
import math

import torch

from vwm.shot_losses import temporal_losses


def normalized(x):
    return x.float() / 255 if x.dtype == torch.uint8 else x.float()


@torch.no_grad()
def quality_metrics(source, output, flow, masks, fps, chunk):
    residual = output - normalized(source).to(output.device)
    mse = residual.square().mean().item()
    temporal = temporal_losses(residual, flow, masks, fps)
    return dict(psnr=-10 * math.log10(max(mse, 1e-12)),
                flow_rms_8bit=255 * math.sqrt(temporal["flow"].item()),
                screen_rms_8bit=255 * math.sqrt(temporal["screen"].item()),
                flow_coverage=masks.mean().item() if masks.numel() else 0.)
