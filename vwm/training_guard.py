"""兼容训练步骤的损失权重和数值检查。"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Curriculum:
    stage: int
    quality: float


def collapse_reason(recent, step):
    if any(not math.isfinite(row[key]) for row in recent for key in ("loss", "grad_norm")):
        return f"第 {step} 步出现非有限损失或梯度"
    if len(recent) >= 50 and all(row["grad_norm"] == 0 for row in recent):
        return f"第 {step} 步前连续 50 步梯度为零"
    return None
