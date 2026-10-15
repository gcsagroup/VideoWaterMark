"""Frame intervals are zero-based [start, end); cuts never get merged."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Segment:
    shot: int
    start: int
    end: int

    @property
    def frames(self):
        return self.end-self.start

    def dict(self):
        return dict(asdict(self), frames=self.frames)


def plan_segments(shots, cfg):
    minimum, maximum = cfg["min_frames"], cfg["max_frames"]
    guard = cfg["boundary_guard_frames"]
    if minimum < 2 or maximum < minimum or guard < 0:
        raise ValueError("Require max_frames >= min_frames >= 2 and nonnegative guard")
    result = []
    previous = 0
    for i, (begin, end) in enumerate(shots):
        if begin != previous or end <= begin:
            raise ValueError("Shots must be contiguous, increasing intervals starting at zero")
        previous = end
        start, stop = begin+guard, end-guard
        length = stop-start
        if length < minimum:
            continue
        if length <= maximum or not cfg["multiple_per_long_shot"]:
            result.append(Segment(i, start, min(stop, start+maximum)))
            continue
        while start+maximum <= stop:
            result.append(Segment(i, start, start+maximum))
            start += maximum
        if cfg["embed_tail"] and stop-start >= minimum:
            result.append(Segment(i, start, stop))
    return result


def capacity(segments, repeat):
    count = len(segments)
    usable = min(count, 255)
    unique = (303 if count else 0) if repeat else max(0, usable*304-1)
    return {"eligible_units": count, "encoded_bits": count*512,
            "protocol_payload_bits": count*336, "data_bits_per_packet": 304,
            "whole_message_terminator_bits": 1,
            "maximum_unique_secret_bits": unique,
            "maximum_unique_secret_bytes": unique//8,
            "repeat_message": repeat, "maximum_packets_per_message": 255}


def candidates(shots, cfg):
    """Return independent decode windows; fallback also crosses detected cuts."""
    emb, ext = cfg["embedding"], cfg["extraction"]
    planned = plan_segments(shots, emb)
    seen = set()
    limit = ext["max_candidates"]
    def add(a, b, kind):
        if a < 0 or b > shots[-1][1] or b-a < emb["min_frames"] or (a,b) in seen:
            return None
        if len(seen) >= limit:
            raise ValueError(f"Candidate limit {limit} exceeded; increase extraction.max_candidates")
        seen.add((a,b))
        return (a,b,kind)
    for seg in planned:
        value = add(seg.start, seg.end, "planned")
        if value:
            yield value
    if not ext["sliding_fallback"]:
        return
    for seg in planned:
        for offset in ext["boundary_offsets"]:
            value = add(seg.start+offset, seg.end+offset, "offset")
            if value:
                yield value
    lengths = sorted(set(ext["window_lengths"]+[emb["min_frames"], emb["max_frames"]]))
    # Search globally too: an erroneous receiver cut must not exclude true windows.
    for length in lengths:
        if not emb["min_frames"] <= length <= emb["max_frames"]:
            continue
        total = shots[-1][1]
        starts = set(range(0, max(0,total-length+1), ext["stride_frames"]))
        if total >= length:
            starts.add(total-length)
        for a,b in shots:
            if b-a >= length:
                starts.update((a,b-length))
        for start in sorted(starts):
            value = add(start,start+length,"sliding")
            if value:
                yield value
