"""Readable, unauthenticated MP4 tags and a private ISO-BMFF UUID box.

The UUID box is appended, preserving every existing media offset.
Neither layer counts as recovery of the watermark in video pixels.
"""
import json
import struct
import uuid
from pathlib import Path

TAG = "vwm_payload"
USER_TYPE = uuid.UUID("7808ad24-90de-4bf8-b732-d12802d8b3ab").bytes
MAX_BYTES = 1024 * 1024


def validate(record):
    from .protocol import Protocol, reassemble
    if not isinstance(record, dict) or record.get("version") != 1:
        raise ValueError("Unsupported file watermark version")
    bits = record.get("bits")
    if not isinstance(bits, str) or len(bits) > 77519 or set(bits) - {"0", "1"}:
        raise ValueError("Invalid file watermark bits")
    encoding = record.get("encoding")
    if encoding not in ("Data", "UTF-8", "GBK", "ASCII", "UTF-16"):
        raise ValueError("Invalid file watermark encoding")
    if encoding == "Data":
        _, packets, _ = Protocol().pack(bits=bits)
    else:
        text = record.get("text")
        if not isinstance(text, str):
            raise ValueError("Missing file watermark text")
        expected, packets, _ = Protocol().pack(text=text, encoding=encoding)
        if expected != bits:
            raise ValueError("Text and bits disagree")
    message = reassemble(packets)
    if message["message_id"] != record.get("message_id"):
        raise ValueError("File watermark message ID mismatch")
    return record


def serialize(bits, text, encoding, message_id):
    record = dict(version=1, bits=bits, text=text,
                  encoding="Data" if text is None else encoding, message_id=message_id)
    validate(record)
    value = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    if len(value.encode("utf-8")) > MAX_BYTES:
        raise ValueError("File watermark exceeds size limit")
    return value


def boxes(stream):
    """Validate top-level boxes, including extended sizes; never scan mdat bytes."""
    end = stream.seek(0, 2)
    offset = 0
    while offset < end:
        stream.seek(offset)
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError("Truncated MP4 box header")
        size, kind = struct.unpack(">I4s", header)
        width = 8
        if size == 1:
            extended = stream.read(8)
            if len(extended) != 8:
                raise ValueError("Truncated extended box size")
            size = struct.unpack(">Q", extended)[0]
            width = 16
        if size == 0:
            size = end-offset
            terminal = True
        else:
            terminal = False
        if size < width or offset+size > end:
            raise ValueError("Invalid MP4 box size")
        yield kind, offset+width, size-width, terminal
        offset += size


def append_uuid(path, value):
    raw = value.encode("utf-8")
    if len(raw) > MAX_BYTES:
        raise ValueError("UUID payload exceeds limit")
    validate(json.loads(value))
    with Path(path).open("rb") as f:
        layout = list(boxes(f))
        if not layout or layout[0][0] != b"ftyp":
            raise ValueError("UUID embedding requires MP4/ISO-BMFF")
        for kind, start, length, terminal in layout:
            if terminal:
                raise ValueError("Cannot append after a size-zero box")
            if kind == b"uuid":
                f.seek(start)
                if f.read(16) == USER_TYPE:
                    raise ValueError("Watermark UUID already present")
    with Path(path).open("ab") as f:
        f.write(struct.pack(">I4s", 24+len(raw), b"uuid")+USER_TYPE+raw)


def read_layers(path):
    import av
    result = {}
    try:
        with av.open(str(path)) as container:
            value = container.metadata.get(TAG)
        if value is None:
            result["metadata"] = {"status": "not_found"}
        elif len(value.encode("utf-8")) > MAX_BYTES:
            raise ValueError("Metadata payload exceeds limit")
        else:
            result["metadata"] = {"status": "found", "payload": validate(json.loads(value))}
    except (ValueError, OSError) as exc:
        result["metadata"] = {"status": "invalid", "error": str(exc)}
    try:
        found = []
        with Path(path).open("rb") as f:
            for kind, start, length, _ in boxes(f):
                if kind != b"uuid":
                    continue
                f.seek(start)
                if length < 16 or f.read(16) != USER_TYPE:
                    continue
                if length-16 > MAX_BYTES:
                    raise ValueError("UUID payload exceeds limit")
                found.append(validate(json.loads(f.read(length-16))))
        if len(found) > 1:
            raise ValueError("Duplicate watermark UUID boxes")
        result["uuid"] = {"status": "found", "payload": found[0]} if found else {"status": "not_found"}
    except (ValueError, OSError, UnicodeError) as exc:
        result["uuid"] = {"status": "invalid", "error": str(exc)}
    payloads = [v["payload"] for v in result.values() if v["status"] == "found"]
    result["conflict"] = len(payloads) == 2 and payloads[0] != payloads[1]
    result["authenticated"] = False
    return result
