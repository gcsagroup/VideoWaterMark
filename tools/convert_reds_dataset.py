#!/usr/bin/env python3
"""Encode each REDS frame directory as one verified H.264 MP4, preserving splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from fractions import Fraction
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import uuid

import av
import numpy as np
from PIL import Image


def save_json(path,data):
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    temporary.replace(path)


def natural(path):
    return tuple((0,int(s)) if s.isdigit() else (1,s.lower()) for s in re.split(r"(\d+)",path.name))


def inventory(folder):
    files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in
                    {".png",".jpg",".jpeg",".bmp",".tif",".tiff"}),key=natural)
    if not files:
        raise ValueError(f"No image frames: {folder}")
    return files,[{"name":p.name,"bytes":p.stat().st_size,"mtime_ns":p.stat().st_mtime_ns} for p in files]


def verify(path,count,width,height,fps):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        if stream.codec_context.name != "h264" or stream.average_rate != fps:
            raise ValueError(f"Unexpected codec/FPS: {path}")
        decoded = 0
        for frame in container.decode(stream):
            if (frame.width,frame.height)!=(width,height):
                raise ValueError(f"Unexpected decoded size: {path}")
            if frame.pts is None or abs(float(frame.pts*frame.time_base)-decoded/fps)>1e-5:
                raise ValueError(f"Unexpected timestamp at frame {decoded}: {path}")
            decoded += 1
        if decoded != count:
            raise ValueError(f"Expected {count} frames, decoded {decoded}: {path}")
        return {"frames":decoded,"width":width,"height":height,"fps":fps,
                "codec":"h264","duration_seconds":decoded/fps,"verified":True}


def convert(job):
    source,target,split,settings = job
    source,target = Path(source),Path(target)
    files,snapshot = inventory(source)
    sidecar = target.with_suffix(".json")
    with Image.open(files[0]) as first:
        width,height = first.size
    if target.exists():
        if not sidecar.exists():
            raise FileExistsError(f"Preserve untracked existing video: {target}")
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        if record.get("source_inventory") != snapshot or record.get("encoding") != settings:
            raise FileExistsError(f"Existing video has different source/config: {target}")
        record["verification"] = verify(target,len(files),width,height,settings["fps"])
        return {**record,"action":"verified_existing"}
    temporary = target.with_name("."+target.stem+"."+uuid.uuid4().hex+".partial.mp4")
    digest = hashlib.sha256()
    started = time.time()
    try:
        with av.open(str(temporary),"w",format="mp4",options={"movflags":"+faststart"}) as out:
            stream = out.add_stream("libx264",rate=settings["fps"])
            stream.width,stream.height = width,height
            stream.pix_fmt = "yuv420p" if width%2==height%2==0 else "yuv444p"
            stream.codec_context.thread_count = settings["threads"]
            stream.time_base = Fraction(1,settings["fps"]*1000)
            stream.codec_context.time_base = stream.time_base
            stream.options = {"crf":str(settings["crf"]),"preset":settings["preset"]}
            for i,path in enumerate(files):
                data = path.read_bytes()
                digest.update(path.name.encode("utf-8")+b"\0")
                digest.update(hashlib.sha256(data).digest())
                with Image.open(io.BytesIO(data)) as image:
                    if image.size!=(width,height):
                        raise ValueError(f"Frame dimensions changed: {path}")
                    array = np.array(image.convert("RGB"))
                frame = av.VideoFrame.from_ndarray(array,format="rgb24")
                frame.pts,frame.time_base = i*1000,Fraction(1,settings["fps"]*1000)
                for packet in stream.encode(frame): out.mux(packet)
            for packet in stream.encode(): out.mux(packet)
        if inventory(source)[1] != snapshot:
            raise RuntimeError(f"Source files changed during conversion: {source}")
        checked = verify(temporary,len(files),width,height,settings["fps"])
        temporary.replace(target)
        record = {"split":split,"sequence":source.name,"source":str(source),"output":str(target),
                  "encoding":settings,"source_inventory":snapshot,"source_content_sha256":digest.hexdigest(),
                  "verification":checked,"output_bytes":target.stat().st_size,
                  "elapsed_seconds":round(time.time()-started,3)}
        save_json(sidecar,record)
        return {**record,"action":"encoded"}
    finally:
        if temporary.exists(): temporary.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=Path("/home/makomiki/DataSet/REDS dataset"))
    p.add_argument("--output",type=Path,default=Path("/home/makomiki/DataSet/REDS Video Dataset"))
    p.add_argument("--fps",type=int,default=24)
    p.add_argument("--crf",type=int,default=18)
    p.add_argument("--preset",default="fast")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--threads",type=int,default=2)
    args = p.parse_args()
    if args.fps<1 or args.workers<1 or args.threads<1 or not 0<=args.crf<=51:
        raise ValueError("Invalid encoding settings")
    args.source,args.output = args.source.resolve(),args.output.resolve()
    if args.source==args.output or args.source in args.output.parents or args.output in args.source.parents:
        raise ValueError("Source and output must be separate, non-overlapping directories")
    args.output.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (args.output/".conversion.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        settings = {"codec":"libx264","fps":args.fps,"crf":args.crf,"preset":args.preset,"threads":args.threads}
        jobs = []
        for split in ("train","test"):
            folders = sorted(p for p in (args.source/split).iterdir() if p.is_dir())
            if not folders: raise ValueError(f"No source sequences in {split}")
            (args.output/split).mkdir(exist_ok=True)
            jobs.extend((str(f),str(args.output/split/(f.name+".mp4")),split,settings) for f in folders)
        summary = {"status":"running","source":str(args.source),"output":str(args.output),
                   "encoding":settings,"workers":args.workers,"total_sequences":len(jobs),
                   "completed":0,"records":[],"errors":[],"started_at":time.time(),"pid":os.getpid()}
        manifest = args.output/"conversion_manifest.json"
        save_json(manifest,summary)
        print(f"START {len(jobs)} sequences; workers={args.workers}; H.264 {args.fps} FPS CRF{args.crf}",flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = {pool.submit(convert,job):job for job in jobs}
            for future in as_completed(pending):
                job = pending[future]
                try:
                    record = future.result()
                    summary["records"].append(record)
                    print(f"[{len(summary['records'])}/{len(jobs)}] {record['split']}/{record['sequence']}.mp4 "
                          f"frames={record['verification']['frames']} {record['action']}",flush=True)
                except Exception as exc:
                    summary["errors"].append({"source":job[0],"error":repr(exc)})
                    print(f"ERROR {job[0]}: {exc}",flush=True)
                summary["completed"] = len(summary["records"])
                save_json(manifest,summary)
        summary["records"].sort(key=lambda r:(r["split"],r["sequence"]))
        summary["status"] = "complete" if not summary["errors"] else "failed"
        summary["elapsed_seconds"] = round(time.time()-summary["started_at"],3)
        summary["split_counts"] = {s:sum(r["split"]==s for r in summary["records"]) for s in ("train","test")}
        summary["total_frames"] = sum(r["verification"]["frames"] for r in summary["records"])
        summary["total_output_bytes"] = sum(r["output_bytes"] for r in summary["records"])
        save_json(manifest,summary)
        print(json.dumps({k:summary[k] for k in ("status","split_counts","total_frames","total_output_bytes","elapsed_seconds")}),flush=True)
        return 0 if summary["status"]=="complete" else 1


if __name__=="__main__":
    raise SystemExit(main())
