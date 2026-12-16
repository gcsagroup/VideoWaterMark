"""V4 推理适配器，支持原始检查点和仅含推理参数的 Safetensors。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch


def available_memory_mb():
    try:
        fields = dict(line.split(":",1) for line in Path("/proc/meminfo").read_text().splitlines())
        return int(fields["MemAvailable"].split()[0])/1024
    except OSError:
        return None


def choose_device(requested):
    if requested != "auto":
        return requested
    if not torch.cuda.is_available():
        return "cpu"
    try:
        result = subprocess.run(["nvidia-smi","--query-compute-apps=pid,process_name",
                                 "--format=csv,noheader"],capture_output=True,text=True,check=True)
        others = [line for line in result.stdout.splitlines()
                  if line.strip() and "gnome-remote-desktop" not in line and
                  line.split(",")[0].strip() != str(os.getpid())]
        return "cpu" if others else "cuda"
    except (OSError,subprocess.CalledProcessError):
        return "cpu"


class Runtime:
    def __init__(self, cfg):
        from vwm.shot_v4 import Watermarker
        self.cfg = cfg
        torch.set_num_threads(cfg["model"]["cpu_threads"])
        self.device = choose_device(cfg["model"]["device"])
        if self.device.startswith("cuda"):
            fraction = cfg["model"].get("cuda_memory_fraction",0.02)
            if not 0 < fraction <= 1:
                raise ValueError("cuda_memory_fraction must be in (0,1]")
            index = torch.device(self.device).index
            torch.cuda.set_per_process_memory_fraction(fraction,torch.cuda.current_device() if index is None else index)
        self.check_memory()
        path = Path(cfg["model"]["checkpoint"])
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix == ".safetensors":
            from safetensors import safe_open
            with safe_open(str(path), framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
                if "config" not in meta:
                    raise ValueError("权重缺少 V4 推理配置")
                checkpoint = {"config": json.loads(meta["config"]), "epoch": int(meta["epoch"]),
                              "model": {k: f.get_tensor(k) for k in f.keys()}}
        else:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model = Watermarker(checkpoint["config"]).eval()
        self.model.load_state_dict(checkpoint["model"],strict=True)
        if cfg["model"]["chunk_frames"] != self.model.config["chunk"]:
            raise ValueError("chunk_frames must match checkpoint chunk for training parity")
        self.model.to(self.device)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream,"sha256").hexdigest()
        self.provenance = {"checkpoint": str(path), "epoch": checkpoint.get("epoch"),
                           "sha256": digest,
                           "device": self.device, "model_config": self.model.config}

    def check_memory(self, extra_mb=0):
        available = available_memory_mb()
        required = self.cfg["model"]["minimum_available_memory_mb"]+extra_mb
        if available is not None and available < required:
            raise RuntimeError(f"Available memory {available:.0f} MiB < required {required:.0f} MiB; "
                               "run after other workloads finish; preserve checkpoint and segment settings")

    @torch.inference_mode()
    def embed(self, arrays, coded, fps, temp_dir):
        from vwm.shot_v4 import embed
        from vwm.frame_memory import release_memory
        self.check_memory(arrays.nbytes / 1024**2)
        x = torch.from_numpy(np.ascontiguousarray(arrays)).permute(0, 3, 1, 2)
        bits = torch.tensor(np.unpackbits(np.frombuffer(coded, dtype=np.uint8)).copy(), dtype=torch.float32)
        y = embed(self.model, x, bits, fps)
        marked = (y.clamp(0, 1)*255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        del x, y, bits
        release_memory()
        return marked

    @torch.inference_mode()
    def features(self, arrays):
        self.check_memory(arrays.nbytes*25/1024**2)
        x = torch.from_numpy(np.array(arrays,copy=True)).permute(0,3,1,2).float().to(self.device)/255
        from vwm.frame_memory import network_autocast
        with network_autocast(self.model):
            features = self.model.extractor(x)
        return features.float().cpu().numpy()

    @torch.inference_mode()
    def aggregate(self, features):
        x = torch.from_numpy(np.array(features,copy=True)).to(self.device)
        return self.model.extractor.aggregate(x).cpu().numpy()
