#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

from Pipeline.core.common import load_config, new_run, save_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="V4 512-bit shot watermark pipeline")
    parser.add_argument("--config",default=str(ROOT/"config.yaml"))
    parser.add_argument("--checkpoint", type=Path, help="推理权重路径，覆盖配置文件中的路径")
    parser.add_argument("--device",choices=["auto","cpu","cuda"])
    sub = parser.add_subparsers(dest="command",required=True)
    for command in ("capacity","embed","extract"):
        p = sub.add_parser(command)
        p.add_argument("input",type=Path)
        p.add_argument("--output",type=Path)
        if command == "extract":
            p.add_argument("--file-only",action="store_true",help="Read metadata/UUID without loading the neural model")
        if command == "embed":
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--text")
            group.add_argument("--text-file",type=Path,help="UTF-8 source text file")
            group.add_argument("--bits")
            group.add_argument("--bits-file",type=Path,help="ASCII 0/1 with optional whitespace")
            p.add_argument("--encoding",choices=["UTF-8","GBK","ASCII","UTF-16"])
            p.add_argument("--comparison",action="store_true")
    p = sub.add_parser("test")
    p.add_argument("--output",type=Path)
    p.add_argument("--valid",type=Path)
    p.add_argument("--pattern",default="*",help="Test input filename glob, e.g. MiniMax_H3*.mp4")
    p.add_argument("--fill-capacity",action="store_true",help="Use deterministic Data to exercise every packet slot")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.checkpoint:
        cfg["model"]["checkpoint"] = str(args.checkpoint.expanduser().resolve())
    if args.device:
        cfg["model"]["device"] = args.device
    if args.command == "test" and args.valid:
        cfg["testing"]["valid_folder"] = str(args.valid.resolve())
    sources = None
    if args.command == "test":
        from Pipeline.tests.video_evaluation import VIDEO_SUFFIXES
        sources = sorted(p for p in Path(cfg["testing"]["valid_folder"]).rglob(args.pattern)
                         if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
        if args.fill_capacity:
            cfg["testing"]["fill_capacity"] = True
    from Pipeline.core.engine import analyze,embed_video,extract_video
    if args.command == "capacity":
        result = analyze(args.input,cfg)
        if args.output:
            save_json(args.output,result)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return 0
    dest = args.output.resolve() if args.output else new_run(cfg["output"]["folder"],args.command)
    dest.mkdir(parents=True,exist_ok=True)
    if args.command == "test" and not sources:
        from Pipeline.tests.video_evaluation import run_evaluation
        result = run_evaluation(cfg,None,dest,sources)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return 2
    if args.command == "extract" and args.file_only:
        from Pipeline.core.file_watermark import read_layers
        result = read_layers(args.input)
        save_json(dest/"file_layers.json",result)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return 0 if not result["conflict"] and any(result[k]["status"] == "found" for k in ("metadata","uuid")) else 2
    from Pipeline.core.model_runtime import Runtime
    runtime = Runtime(cfg)
    print(f"device={runtime.device}; output={dest}",flush=True)
    if args.command == "embed":
        text = args.text_file.read_text(encoding="utf-8-sig") if args.text_file else args.text
        bits = args.bits_file.read_text(encoding="ascii") if args.bits_file else args.bits
        bits = "".join(bits.split()) if bits is not None else None
        result,_,_ = embed_video(args.input,cfg,runtime,dest,text=text,bits=bits,
                               encoding=args.encoding,comparison=args.comparison)
    elif args.command == "extract":
        result = extract_video(args.input,cfg,runtime,dest)
    else:
        from Pipeline.tests.video_evaluation import run_evaluation
        result = run_evaluation(cfg,runtime,dest,sources)
    print(json.dumps({"status":result["status"],"output":str(dest)},ensure_ascii=False))
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError,FileNotFoundError,FileExistsError,RuntimeError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        sys.exit(1)
