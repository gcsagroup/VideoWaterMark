import json
from pathlib import Path
import time
import uuid

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    path = Path(path or ROOT/"config.yaml").resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for section, key in (("model","checkpoint"), ("output","folder"), ("testing","valid_folder")):
        value = Path(cfg[section][key]).expanduser()
        cfg[section][key] = str((path.parent/value).resolve()) if not value.is_absolute() else str(value)
    layers = cfg.setdefault("file_watermark", {"metadata": False, "uuid": False})
    for key in ("metadata", "uuid"):
        if not isinstance(layers.get(key), bool):
            raise ValueError(f"file_watermark.{key} must be a YAML boolean")
    if not isinstance(cfg["protocol"].get("whiten", False), bool):
        raise ValueError("protocol.whiten must be a YAML boolean")
    emb, ext = cfg["embedding"], cfg["extraction"]
    if not 2 <= emb["min_frames"] <= emb["max_frames"]:
        raise ValueError("Require 2 <= min_frames <= max_frames")
    if emb["boundary_guard_frames"] < 0:
        raise ValueError("Negative boundary guard")
    if cfg["scene"]["min_scene_len"] != 1:
        raise ValueError("scene.min_scene_len must be 1; short shots are filtered separately")
    if cfg["scene"]["detector"] not in ("content","adaptive"):
        raise ValueError("Use a hard-cut detector: content or adaptive")
    if ext["stride_frames"] < 1 or ext["max_candidates"] < 1 or ext["min_confirmations"] < 1:
        raise ValueError("Invalid extraction search limits")
    if cfg["model"]["chunk_frames"] < 1 or cfg["model"]["cpu_threads"] < 1:
        raise ValueError("Model chunk/threads must be positive")
    for key in ("multiple_per_long_shot", "embed_tail", "repeat_message"):
        if not isinstance(emb[key], bool):
            raise ValueError(f"embedding.{key} must be a YAML boolean")
    cfg["config_source"] = str(path)
    return cfg


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def new_run(folder, prefix):
    dest = Path(folder)/(prefix+"_"+time.strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8])
    dest.mkdir(parents=True, exist_ok=False)
    return dest
