"""用实际 H.264 往返验证编码扰动。"""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from Pipeline.core.media import VideoWriter, frames


def resize_video(video, scale):
    flat = F.interpolate(video.flatten(0, 1), scale_factor=scale, mode="bilinear", align_corners=False)
    return flat.unflatten(0, video.shape[:2])


def codec_roundtrip(video, crf, fps):
    rate = Fraction(fps).limit_denominator(100000)
    h, w = video.shape[-2:]
    meta = dict(rate=str(rate), time_base=str(1 / rate), width=w, height=h)
    result = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "clip.mp4"
        for clip in video.detach():
            writer = VideoWriter(path, meta, crf=crf)
            try:
                for index, x in enumerate(clip):
                    rgb = (x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0)
                    writer.write(rgb.cpu().numpy(), index, 1 / rate)
            finally:
                writer.close()
            output = np.stack([x for x, _, _ in frames(path)])
            result.append(torch.from_numpy(output).permute(0, 3, 1, 2))
    return torch.stack(result).to(video) / 255
