"""基于公开网络结构及 Weight 版参数实现的 V4 兼容推理。"""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .frame_memory import network_autocast


def conv(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1),
                         nn.GroupNorm(8, outputs), nn.SiLU())


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(conv(channels, channels),
                                 nn.Conv2d(channels, channels, 3, padding=1),
                                 nn.GroupNorm(8, channels))

    def forward(self, x):
        return F.silu(x + self.net(x))


class Extractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            conv(6, 48, 2), Residual(48), conv(48, 96, 2), Residual(96),
            conv(96, 192, 2), Residual(192), conv(192, 256, 2),
            Residual(256), Residual(256))
        self.reduce = nn.Conv2d(256, 4, 1)
        self.temporal = nn.Conv1d(512, 512, 3, padding=1, groups=512)
        self.confidence = nn.Linear(512, 512)

    def forward(self, x):
        detail = x - F.avg_pool2d(x, 17, 1, 8)
        features = self.net(torch.cat((x, detail), 1))
        return F.adaptive_avg_pool2d(self.reduce(features), (8, 16)).flatten(1)

    def aggregate(self, frames):
        logits = frames + self.temporal(frames.T.unsqueeze(0))[0].T
        return (logits * self.confidence(logits).softmax(dim=0)).sum(0)


class Message(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(4, 32, 1), nn.SiLU(), nn.Conv2d(32, 32, 1))

    def forward(self, bits):
        return self.net((bits.float() * 2 - 1).reshape(1, 4, 8, 16))


class Embedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = Message()
        self.s1 = nn.Sequential(conv(3, 48, 2), Residual(48))
        self.s2 = nn.Sequential(conv(48, 96, 2), Residual(96))
        self.s3 = nn.Sequential(conv(96, 192, 2), Residual(192))
        self.inject = conv(224, 256)
        self.body = nn.Sequential(Residual(256), Residual(256))
        self.attn = nn.MultiheadAttention(256, 8, batch_first=True)
        self.norm = nn.LayerNorm(256)
        self.gate = nn.Conv2d(512, 256, 1)
        self.d2 = nn.Sequential(conv(384, 128), Residual(128))
        self.d1 = nn.Sequential(conv(176, 64), Residual(64))
        self.head = nn.Conv2d(64, 3, 3, padding=1)
        self.strength = nn.Conv2d(64, 1, 3, padding=1)

    def forward(self, x, message, previous, motion, fps):
        low = self.s1(x)
        middle = self.s2(low)
        deep = self.s3(middle)
        state = self.body(self.inject(torch.cat((deep, resize(message, deep.shape[-2:])), 1)))
        tokens = self.norm(F.adaptive_avg_pool2d(state, (4, 8)).flatten(2).transpose(1, 2))
        attended = self.attn(tokens, tokens, tokens, need_weights=False)[0]
        state = state + resize(attended.transpose(1, 2).reshape(1, 256, 4, 8), state.shape[-2:])
        if previous is not None:
            aligned, mask = align(previous, *motion)
            gate = self.gate(torch.cat((state, aligned), 1)).sigmoid().pow(30 / fps) * mask
            state = state + gate * (aligned - state)

        size = middle.shape[-2:]
        x2 = self.d2(torch.cat((resize(state, size), middle, resize(message, size)), 1))
        x1 = self.d1(torch.cat((resize(x2, low.shape[-2:]), low), 1))
        raw = resize(self.head(x1), x.shape[-2:]).float()
        high = raw - F.avg_pool2d(raw, 31, 1, 15)
        gain = 0.1 + 0.9 * resize(self.strength(x1), x.shape[-2:]).float().sigmoid()
        return 0.075 * high.tanh() * gain, state


class Watermarker(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config["payload"] != 512 or config["protocol"] != "shot_v4_structured512":
            raise ValueError("需要 V4 512 位模型配置")
        self.config = config
        self.embedder = Embedder()
        self.extractor = Extractor()

    def counts(self):
        return {name: sum(p.numel() for p in child.parameters())
                for name, child in self.named_children()}


def align(state, flow, reliability):
    height, width = state.shape[-2:]
    y, x = torch.meshgrid(torch.arange(height, device=state.device),
                          torch.arange(width, device=state.device), indexing="ij")
    delta = resize(flow[None].to(state.device), (height, width))[0]
    grid = torch.stack(((x + 0.5) * 2 / width - 1 + delta[0] * 2 / flow.shape[-1],
                        (y + 0.5) * 2 / height - 1 + delta[1] * 2 / flow.shape[-2]), -1)
    valid = grid.abs().amax(-1) <= 1
    mask = resize(reliability[None].to(state.device), (height, width)) * valid
    return F.grid_sample(state.float(), grid[None], align_corners=False), mask


def estimate_flow(frames, height):
    """以当前帧为基准反向采样上一帧，用亮度差抑制遮挡区域。"""
    h, w = frames.shape[-2:]
    height = min(height, h)
    width = round(height * w / h)
    previous = None
    flows, masks = [], []
    y, x = np.mgrid[:height, :width].astype(np.float32)
    for frame in frames:
        if frame.dtype != torch.uint8:
            frame = (frame.detach().float().clamp(0, 1) * 255).round().byte()
        gray = cv2.cvtColor(frame.permute(1, 2, 0).cpu().numpy(), cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
        if previous is not None:
            flow = cv2.calcOpticalFlowFarneback(gray, previous, None, .5, 3, 15, 3, 5, 1.2, 0)
            warped = cv2.remap(previous, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR)
            masks.append(np.exp(-np.abs(gray.astype(np.float32) - warped) / 20))
            flows.append(flow)
        previous = gray
    if not flows:
        return torch.empty(0, 2, height, width), torch.empty(0, 1, height, width)
    return torch.from_numpy(np.stack(flows)).permute(0, 3, 1, 2), torch.from_numpy(np.stack(masks))[:, None]


def embed(model, frames, bits, fps, flow=None):
    if bits.numel() != 512 or not len(frames) or fps <= 0:
        raise ValueError("需要 512 位消息、非空视频片段和正帧率")
    cfg = model.config
    fps = float(fps)
    device = next(model.parameters()).device
    if flow is None:
        flow = estimate_flow(frames, cfg["flow_height"])
    h, w = frames.shape[-2:]
    height = cfg["height"]
    size = (height, max(8, round(height * w / h / 8) * 8))
    fade = round(cfg["fade_seconds"] * fps)
    previous = None
    residuals = []
    with network_autocast(model):
        message = model.embedder.message(bits.to(device))
    for i, frame in enumerate(frames):
        x = frame[None].to(device).float()
        if frame.dtype == torch.uint8:
            x = x / 255
        motion = None if i == 0 else (flow[0][i - 1], flow[1][i - 1])
        with network_autocast(model):
            delta, previous = model.embedder(resize(x, size), message, previous, motion, fps)
        gray = x.mean(1, keepdim=True)
        detail = (gray - F.avg_pool2d(gray, 5, 1, 2)).abs()
        mask = cfg["texture_floor"] + (1 - cfg["texture_floor"]) * (detail * 20).clamp(max=1)
        weight = min(1., (i + 1) / max(1, fade), (len(frames) - i) / max(1, fade))
        residuals.append(resize(delta, (h, w)) * mask * weight)
    residual = torch.cat(residuals)
    limit = 10 ** (-cfg["min_psnr"] / 10)
    scale = (limit / residual.square().mean().clamp_min(1e-12)).sqrt().clamp(max=1)
    original = frames.to(device).float()
    if frames.dtype == torch.uint8:
        original = original / 255
    return (original + residual * scale).clamp(0, 1)


def extract(model, frames):
    features = []
    device = next(model.parameters()).device
    with network_autocast(model):
        for batch in frames.split(model.config["chunk"]):
            features.append(model.extractor(batch.to(device)).float())
    return model.extractor.aggregate(torch.cat(features))
