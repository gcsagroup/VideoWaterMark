"""Bounded-memory PyAV media IO; source PTS and audio timing are preserved."""
from fractions import Fraction
import heapq
from pathlib import Path

import av
import numpy as np


def inspect_video(path):
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("Input contains no video stream")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        if not rate or rate <= 0:
            raise ValueError("Cannot determine video frame rate")
        times, sizes = [], set()
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("Video frame is missing a timestamp")
            times.append(float(frame.pts*frame.time_base))
            sizes.add((frame.width,frame.height))
        if not times or len(sizes) != 1:
            raise ValueError("Empty video or changing frame dimensions are unsupported")
        if any(b <= a for a,b in zip(times,times[1:])):
            raise ValueError("Video timestamps must strictly increase")
        width,height = next(iter(sizes))
        delta = np.diff(times)
        return {"path": str(Path(path).resolve()), "frames": len(times), "width": width,
                "height": height, "fps": float(rate), "rate": str(rate),
                "time_base": str(stream.time_base), "start_seconds": times[0],
                "duration_seconds": times[-1]-times[0]+1/float(rate),
                "variable_frame_rate": bool(len(delta) and np.ptp(delta) > .002),
                "audio_streams": len(container.streams.audio)}


def detect_shots(path, info, cfg):
    import cv2
    from scenedetect.detectors import ContentDetector,AdaptiveDetector
    if cfg["detector"] == "adaptive":
        detector = AdaptiveDetector(adaptive_threshold=cfg["adaptive_threshold"],
                                    min_content_val=cfg["min_content_val"],
                                    window_width=cfg["window_width"],min_scene_len=1)
    else:
        detector = ContentDetector(threshold=cfg["threshold"],min_scene_len=1)
    # Feed PySceneDetect directly with the SAME PyAV iterator used by embedding.
    # This avoids backend frame-counter/EOF differences (notably delayed B frames).
    cuts = []
    decoded_count = 0
    for index,(array,_,_) in enumerate(frames(path)):
        bgr = cv2.cvtColor(array,cv2.COLOR_RGB2BGR)
        scale = cfg["downscale"]
        if scale > 1:
            bgr = cv2.resize(bgr,(max(1,array.shape[1]//scale),max(1,array.shape[0]//scale)),
                             interpolation=cv2.INTER_AREA)
        cuts.extend(detector.process_frame(index,bgr))
        decoded_count += 1
    cuts.extend(detector.post_process(decoded_count-1))
    cuts = sorted({cut for cut in cuts if 0 < cut < info["frames"]})
    if decoded_count != info["frames"]:
        raise ValueError("Scene detector and PyAV disagree on decoded frame count")
    boundaries = [0]+cuts+[info["frames"]]
    return list(zip(boundaries,boundaries[1:]))


def frames(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        for frame in container.decode(stream):
            yield frame.to_ndarray(format="rgb24"), frame.pts, frame.time_base


class VideoWriter:
    def __init__(self, path, info, crf=18, preset="fast", width=None, height=None):
        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream("libx264", rate=Fraction(info["rate"]))
        self.stream.width = width or info["width"]
        self.stream.height = height or info["height"]
        # Do not silently crop odd input dimensions.
        self.stream.pix_fmt = "yuv420p" if self.stream.width%2 == self.stream.height%2 == 0 else "yuv444p"
        self.stream.time_base = Fraction(info["time_base"])
        self.stream.codec_context.time_base = Fraction(info["time_base"])
        self.stream.codec_context.thread_count = 2
        self.stream.options = {"crf": str(crf), "preset": preset}

    def write(self, array, pts, time_base):
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(array), format="rgb24")
        frame.pts, frame.time_base = pts, time_base
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def remux_audio(video, source, destination, preserve=True, metadata=None):
    """Merge encoded video and original audio packets in DTS order, no shell/FFmpeg."""
    with av.open(str(video)) as vin, av.open(str(source)) as ain, av.open(str(destination),"w", options={"movflags":"use_metadata_tags"} if metadata else {}) as out:
        if metadata:
            out.metadata.update(metadata)
        inputs = [vin.streams.video[0]] + (list(ain.streams.audio) if preserve else [])
        outputs = [out.add_stream_from_template(stream) for stream in inputs]
        for src,dst in zip(inputs,outputs):
            dst.metadata.update(src.metadata)
        # Use a separate source container per audio iterator to avoid sharing a demux cursor.
        extra = []
        iterators = [iter(vin.demux(inputs[0]))]
        try:
            for stream in inputs[1:]:
                c = av.open(str(source)); extra.append(c)
                iterators.append(iter(c.demux(c.streams[stream.index])))
            heap = []
            def push(i):
                for packet in iterators[i]:
                    if packet.dts is not None:
                        heapq.heappush(heap,(packet.dts*packet.time_base,i,packet))
                        break
            for i in range(len(iterators)):
                push(i)
            while heap:
                _,i,packet = heapq.heappop(heap)
                packet.stream = outputs[i]
                out.mux(packet)
                push(i)
        finally:
            for c in extra:
                c.close()


def transcode(source, dest, crf, half=False):
    import cv2
    info = inspect_video(source)
    width = max(2,(info["width"]//2)//2*2) if half else info["width"]
    height = max(2,(info["height"]//2)//2*2) if half else info["height"]
    temporary = Path(dest).with_name(Path(dest).stem+".video_only.mp4")
    writer = VideoWriter(temporary,info,crf,width=width,height=height)
    try:
        for array,pts,tb in frames(source):
            if half:
                array = cv2.resize(array,(width,height),interpolation=cv2.INTER_AREA)
            writer.write(array,pts,tb)
    finally:
        writer.close()
    remux_audio(temporary,source,dest)
    temporary.unlink()
    return inspect_video(dest)
