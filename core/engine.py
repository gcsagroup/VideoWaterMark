from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import tempfile
import hashlib

import numpy as np

from .common import save_json
from .media import VideoWriter, detect_shots, frames, inspect_video, remux_audio
from .planning import candidates, capacity, plan_segments
from .protocol import Protocol, bits_bytes, reassemble
from .payload_metrics import measure


# 可逆位均衡只作用于画面层。固定掩码不提供加密或身份验证。
MASK = hashlib.sha512(b"GCSA-VideoWaterMark-v4").digest()
SIGNS = 1.0 - 2.0 * np.unpackbits(np.frombuffer(MASK, dtype=np.uint8)).astype(np.float32)


def decode_window(protocol, logits):
    # 优先兼容原始视频。两种路径都必须通过纠错、CRC 和协议检查。
    try:
        return protocol.decode(np.packbits(logits > 0).tobytes())
    except ValueError:
        return protocol.decode(np.packbits(logits * SIGNS > 0).tobytes())


def analyze(source, cfg):
    info = inspect_video(source)
    import av
    with av.open(str(source)) as container:
        ctx = container.streams.video[0].codec_context
        if ctx.color_trc in (16, 18) or any(n in ctx.format.name for n in ('10', '12')):
            raise ValueError('PQ/HLG/high-bit-depth requires explicit preprocessing, as in training')
    if info['variable_frame_rate'] or info['width'] % 2 or info['height'] % 2:
        raise ValueError('Training-aligned inference requires CFR and even dimensions')
    shots = detect_shots(source,info,cfg["scene"])
    segments = plan_segments(shots,cfg["embedding"])
    return {"video": info, "shots": shots, "segments": [s.dict() for s in segments],
            "capacity": capacity(segments,cfg["embedding"]["repeat_message"])}


def embed_video(source, cfg, runtime, dest, *, text=None, bits=None, encoding=None, comparison=False):
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    target = dest/"watermarked.mp4"
    if target.exists() or (dest/"embed.json").exists():
        raise FileExistsError(f"Output already exists: {dest}")
    analysis = analyze(source,cfg)
    save_json(dest/"analysis.json",analysis)
    protocol = Protocol(cfg["protocol"]["magic"])
    secret,packets,coded = protocol.pack(text=text,bits=bits,encoding=encoding or cfg["embedding"]["default_encoding"])
    from .file_watermark import serialize, append_uuid, read_layers, TAG
    layer_cfg = cfg.get("file_watermark", {})
    file_value = serialize(secret, text, encoding or cfg["embedding"]["default_encoding"], packets[0].message_id)
    units = analysis["segments"]
    repeat = cfg["embedding"]["repeat_message"]
    if not units:
        raise ValueError("No eligible shot segments; capacity is zero")
    if repeat and len(packets) != 1:
        raise ValueError("repeat_message=true repeats the entire secret in EVERY unit; maximum is 303 bits")
    if not repeat and len(packets) > len(units):
        raise ValueError(f"Secret needs {len(packets)} packets; video has {len(units)} units "
                         f"({analysis['capacity']['maximum_unique_secret_bits']} secret bits)")
    assignments = [dict(unit,packet_index=0 if repeat else i)
                   for i,unit in enumerate(units if repeat else units[:len(packets)])]
    manifest = {**analysis, "source": str(Path(source).resolve()), "config": cfg,
                "model": runtime.provenance, "message_id": packets[0].message_id,
                "packet_count": len(packets), "secret_bit_length": len(secret),
                "assignments": assignments, "status": "running"}
    save_json(dest/"embed.json",manifest)
    lookup = {a["start"]:a for a in assignments}
    info = analysis["video"]
    comparison_path = dest/"comparison.mp4"
    # Temporary disk is bounded by one embedding unit, never the entire uncompressed video.
    with tempfile.TemporaryDirectory(prefix="embed_",dir=dest) as temporary:
        video_only = Path(temporary)/"video.mp4"
        writer = VideoWriter(video_only,info,cfg["output"]["crf"],cfg["output"]["preset"])
        source_frames = iter(frames(source))
        index = 0
        try:
            while index < info["frames"]:
                assignment = lookup.get(index)
                count = assignment["end"]-index if assignment else 1
                runtime.check_memory(count*info["width"]*info["height"]*3*3/1024**2)
                batch = [next(source_frames) for _ in range(count)]
                original = np.stack([f[0] for f in batch])
                if assignment:
                    print(f"embed frames [{index},{index+count}) packet {assignment['packet_index']+1}/{len(packets)}",flush=True)
                    packet = coded[assignment["packet_index"]]
                    if cfg["protocol"].get("whiten", False):
                        packet = bytes(a ^ b for a, b in zip(packet, MASK, strict=True))
                    marked = runtime.embed(original,packet,info["fps"],temporary)
                else:
                    marked = original
                for j,(_,pts,tb) in enumerate(batch):
                    writer.write(marked[j],pts,tb)
                index += count
        finally:
            source_frames.close()
            writer.close()
        remux_audio(video_only,source,target,cfg["output"]["preserve_audio"],
                    metadata={TAG:file_value} if layer_cfg.get("metadata",False) else None)
        if layer_cfg.get("uuid",False):
            append_uuid(target,file_value)
    manifest["file_layers"] = read_layers(target)
    import json
    expected_file_payload = json.loads(file_value)
    for layer in ("metadata", "uuid"):
        if layer_cfg.get(layer,False):
            found = manifest["file_layers"][layer]
            if found["status"] != "found" or found["payload"] != expected_file_payload:
                raise RuntimeError(f"File watermark read-back verification failed: {layer}")
    output_info = inspect_video(target)
    if output_info["frames"] != info["frames"]:
        raise RuntimeError("Output frame count differs from input")
    if comparison:
        comp = VideoWriter(comparison_path,info,18,width=info["width"]*2)
        left,right = frames(source),frames(target)
        try:
            for (original,pts,tb),(marked,_,_) in zip(left,right,strict=True):
                comp.write(np.concatenate((original,marked),axis=1),pts,tb)
        finally:
            left.close(); right.close(); comp.close()
    manifest.update(status="complete",output=str(target),output_video=output_info,
                    comparison=str(comparison_path) if comparison else None)
    save_json(dest/"embed.json",manifest)
    return manifest,coded,secret


def extract_video(source,cfg,runtime,dest,diagnostics=None):
    """Blind extraction. diagnostics is optional sender-known BER scoring only."""
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"extract.json").exists():
        raise FileExistsError(dest/"extract.json")
    from .file_watermark import read_layers
    file_layers = read_layers(source)
    save_json(dest/"file_layers.json",file_layers)
    analysis = analyze(source,cfg)
    info = analysis["video"]
    protocol = Protocol(cfg["protocol"]["magic"])
    windows = list(candidates(analysis["shots"],cfg))
    hits = []
    failures = defaultdict(int)
    grouped = defaultdict(list)
    with tempfile.TemporaryDirectory(prefix="features_",dir=dest) as temporary:
        cached = np.memmap(Path(temporary)/"features.f32",mode="w+",dtype=np.float32,
                           shape=(info["frames"],512))
        chunk = cfg["model"]["chunk_frames"]
        batch,start = [],0
        for array,_,_ in frames(source):
            batch.append(array)
            if len(batch) == chunk:
                cached[start:start+len(batch)] = runtime.features(np.stack(batch))
                start += len(batch); batch = []
        if batch:
            cached[start:start+len(batch)] = runtime.features(np.stack(batch))
        for begin,end,kind in windows:
            logits = runtime.aggregate(cached[begin:end])
            try:
                packet = decode_window(protocol, logits)
            except ValueError as exc:
                failures[str(exc)] += 1
                continue
            hit = {"start": begin,"end": end,"kind":kind,
                   "message_id":packet.message_id,"encoding":packet.encoding,
                   "packet_index":packet.index,"packet_count":packet.total,
                   "corrected_symbols":packet.corrected_symbols}
            hits.append(hit)
            grouped[(packet.message_id,packet.encoding,packet.total)].append(packet)
        raw_diagnostics = None
        if diagnostics is not None:
            raw_diagnostics = []
            for assignment,expected,secret_fragment in diagnostics:
                begin,end = assignment["start"],assignment["end"]
                if end > info["frames"]:
                    raw_diagnostics.append({"start":begin,"end":end,"error":"frame count changed"})
                    continue
                logits = runtime.aggregate(cached[begin:end])
                if cfg["protocol"].get("whiten", False):
                    logits = logits * SIGNS
                correct = np.unpackbits(np.frombuffer(expected,dtype=np.uint8)).astype(bool)
                received = logits > 0
                errors = int(np.count_nonzero(received != correct))
                try:
                    actual = protocol.decode(np.packbits(received).tobytes())
                    success = protocol.encode(actual) == expected
                except ValueError:
                    success = False
                raw_diagnostics.append({"start":begin,"end":end,"bit_errors":errors,
                                        "bit_accuracy":1-errors/512,"ecc_packet_exact":success,
                                        **measure(logits,secret_fragment,protocol)})
        del cached
    messages,unresolved = [],[]
    for key,packets in grouped.items():
        votes = defaultdict(int)
        for p in packets:
            votes[(p.index,p.bits)] += 1
        required = cfg["extraction"]["min_confirmations"]
        # A conflict is never silently hidden by voting.
        conflicts = [i for i in range(key[2]) if len({p.bits for p in packets if p.index==i}) > 1]
        confirmed = [p for p in packets if votes[(p.index,p.bits)] >= required]
        try:
            if conflicts:
                raise ValueError(f"Conflicting payloads at packet indices {conflicts}")
            message = reassemble(confirmed)
            stem = f"message_{key[0]:04x}_enc{key[1]}_n{key[2]}"
            (dest/(stem+".bits.txt")).write_text(message["bits"],encoding="ascii")
            (dest/(stem+".bin")).write_bytes(bits_bytes(message["bits"]))
            if message["text"] is not None:
                (dest/(stem+".txt")).write_text(message["text"],encoding="utf-8")
            message["output_stem"] = str(dest/stem)
            messages.append(message)
        except (ValueError,UnicodeError) as exc:
            unresolved.append({"message_id":key[0],"encoding":key[1],"total":key[2],
                               "received_indices":sorted({p.index for p in confirmed}),"reason":str(exc)})
    result = {"status":"complete" if messages and not unresolved else "partial" if hits else "not_found",
              "source":str(Path(source).resolve()),"video":info,"shots":analysis["shots"],
              "model":runtime.provenance,"config":cfg,"candidate_count":len(windows),
              "valid_packet_windows":hits,"rejections":dict(failures),"messages":messages,
              "unresolved":unresolved, "file_layers":file_layers,
              "known_boundary_diagnostics":raw_diagnostics}
    save_json(dest/"extract.json",result)
    return result
