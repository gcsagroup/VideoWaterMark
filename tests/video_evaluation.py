"""End-to-end tests on encoded output; receiver never consumes embed manifests."""
from pathlib import Path
import shutil
import random
import hashlib
import traceback

from Pipeline.core.common import save_json
from Pipeline.core.engine import analyze,embed_video, extract_video
from Pipeline.core.media import transcode
from Pipeline.core.payload_metrics import combine

VIDEO_SUFFIXES = {".mp4",".mkv",".mov",".avi",".webm",".m4v",".ts"}


def score(result,expected):
    diagnostics = result["known_boundary_diagnostics"] or []
    return combine(diagnostics)


def run_evaluation(cfg,runtime,dest,sources=None):
    dest = Path(dest)
    snapshot = dest/"source_snapshot"
    snapshot.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    for folder in ('core', 'training', 'configs', 'tests'):
        shutil.copytree(root/folder, snapshot/folder, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(root.parent/'vwm', snapshot/'vwm', ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('pipeline.py', 'config.yaml', 'requirements.txt'):
        shutil.copy2(root/name, snapshot/name)
    save_json(snapshot/"effective_config.json",cfg)
    valid = Path(cfg["testing"]["valid_folder"])
    valid.mkdir(parents=True,exist_ok=True)
    sources = sources if sources is not None else sorted(p for p in valid.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
    report = {"status":"running","config":cfg,"videos":[],"input_count":len(sources), "evaluation_scope":"encoded_file_end_to_end; payload metrics use known sender windows; not finetune tensor attacks"}
    save_json(dest/"report.json",report)
    if not sources:
        report.update(status="no_inputs",note=f"Put test videos in {valid}; no real-video accuracy measured")
        save_json(dest/"report.json",report)
        return report
    for index,source in enumerate(sources):
        folder = dest/f"{index:03d}_{Path(source).stem}"
        folder.mkdir(parents=True)
        row = {"source":str(source),"attacks":{}}
        report["videos"].append(row)
        try:
            print(f"evaluate {source}",flush=True)
            analysis = analyze(source,cfg)
            save_json(folder/"analysis.json",analysis)
            row["shots"] = analysis["shots"]
            row["eligible_units"] = analysis["capacity"]["eligible_units"]
            if not row["eligible_units"]:
                row.update(status="ineligible",reason="All detected shots are shorter than the configured minimum; no watermark embedded")
                if cfg["testing"]["negative_control"]:
                    negative = extract_video(source,cfg,runtime,folder/"extract_unmarked")
                    row["negative_control"] = {"accepted_messages":len(negative["messages"]),
                                               "valid_packet_windows":len(negative["valid_packet_windows"]),
                                               "candidate_count":negative["candidate_count"]}
                save_json(dest/"report.json",report)
                continue
            kwargs = {"bits":cfg["testing"]["bits"]} if cfg["testing"]["bits"] is not None else {"text":cfg["testing"]["text"],"encoding":cfg["testing"]["encoding"]}
            if cfg["testing"].get("fill_capacity",False):
                length = analysis["capacity"]["maximum_unique_secret_bits"]
                if not length:
                    save_json(folder/"analysis.json",analysis)
                    raise ValueError("No eligible units for capacity-filled test")
                video_seed = int.from_bytes(hashlib.sha256((str(cfg["testing"].get("random_seed",20261008))+":"+Path(source).relative_to(valid).as_posix()).encode()).digest()[:8],"big")
                rng = random.Random(video_seed)
                row["random_seed"] = video_seed
                kwargs = {"bits":"".join(str(rng.getrandbits(1)) for _ in range(length))}
                row["test_secret_bits"] = length
            manifest,coded,secret = embed_video(source,cfg,runtime,folder/"embed",comparison=True,**kwargs)
            (folder/"expected.bits.txt").write_text(secret,encoding="ascii")
            diagnostics = [(a,coded[a["packet_index"]],secret[a["packet_index"]*304:(a["packet_index"]+1)*304])
                           for a in manifest["assignments"]]
            clean = folder/"embed"/"watermarked.mp4"
            variants = [("encoded",clean),
                        ("reencoded",folder/"reencoded.mp4"),
                        ("half_resolution",folder/"half_resolution.mp4"),
                        ("half_reencoded",folder/"half_reencoded.mp4")]
            for name,path in variants:
                try:
                    print(f"  attack {name}",flush=True)
                    if name == "reencoded":
                        transcode(clean,path,cfg["testing"]["reencode_crf"])
                    elif name == "half_resolution":
                        transcode(clean,path,cfg["testing"]["half_crf"],half=True)
                    elif name == "half_reencoded":
                        transcode(folder/"half_resolution.mp4",path,cfg["testing"]["reencode_crf"])
                    result = extract_video(path,cfg,runtime,folder/("extract_"+name),diagnostics)
                    row["attacks"][name] = score(result,secret)
                    row["attacks"][name]["blind_exact_message"] = any(m["bits"] == secret for m in result["messages"])
                    row["attacks"][name]["file_layers"] = result["file_layers"]
                except Exception:
                    row["attacks"][name] = {"error":traceback.format_exc()}
                save_json(dest/"report.json",report)
            if cfg["testing"]["negative_control"]:
                negative = extract_video(source,cfg,runtime,folder/"extract_unmarked")
                row["negative_control"] = {"accepted_messages":len(negative["messages"]),
                                           "valid_packet_windows":len(negative["valid_packet_windows"]),
                                           "candidate_count":negative["candidate_count"]}
            row["status"] = "complete" if all("error" not in r for r in row["attacks"].values()) else "failed"
        except Exception:
            row.update(status="failed",error=traceback.format_exc())
        save_json(dest/"report.json",report)
    report["status"] = "complete" if all(v.get("status") in ("complete","ineligible") for v in report["videos"]) else "failed"
    report["ineligible_videos"] = sum(v.get("status")=="ineligible" for v in report["videos"])
    eligible_count = len(sources)-report["ineligible_videos"]
    report["summary"] = {}
    for name in ("encoded","reencoded","half_resolution","half_reencoded"):
        rows = [v["attacks"][name] for v in report["videos"] if name in v["attacks"] and "error" not in v["attacks"][name]]
        report["summary"][name] = {"attempted_videos":len(sources),"evaluated_videos":len(rows),
                                   "eligible_videos":eligible_count,**combine(rows)}
    save_json(dest/"report.json",report)
    from .summarize_video_evaluation import summarize
    summarize(dest)
    return report
