import copy
from fractions import Fraction
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from Pipeline.core.common import load_config
from Pipeline.core.media import VideoWriter,detect_shots,frames,inspect_video,remux_audio,transcode
from Pipeline.core.planning import capacity,plan_segments,candidates
from Pipeline.core.protocol import Protocol,Packet,reassemble,USER_BITS
from Pipeline.core.payload_metrics import measure,combine


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = Protocol()

    def roundtrip(self,**kwargs):
        bits,packets,coded = self.protocol.pack(**kwargs)
        self.assertTrue(all(len(c)==64 for c in coded))
        recovered = reassemble([self.protocol.decode(c) for c in reversed(coded)])
        self.assertEqual(recovered["bits"],bits)
        return recovered

    def test_encodings(self):
        for encoding,text in [("UTF-8","中文🙂"*40),("GBK","中文测试"*40),
                              ("ASCII","a\x00b"*40),("UTF-16","中文🙂\x00"*40)]:
            with self.subTest(encoding=encoding):
                self.assertEqual(self.roundtrip(text=text,encoding=encoding)["text"],text)

    def test_arbitrary_bits_and_trailing_zeros(self):
        for count in [0,1,7,8,302,303,304,305,607,608,609,2000]:
            for bit in "01":
                with self.subTest(count=count,bit=bit):
                    self.roundtrip(bits=bit*count)
        self.roundtrip(bits="101"+"0"*700)

    def test_rs_corrects_eight_symbols(self):
        _,_,coded = self.protocol.pack(bits="101001"*50)
        rng = random.Random(817)
        for _ in range(30):
            damaged = bytearray(coded[0])
            for position in rng.sample(range(64),8):
                damaged[position] ^= rng.randrange(1,256)
            self.assertEqual(self.protocol.encode(self.protocol.decode(damaged)),coded[0])

    def test_random_and_over_limit_rejected(self):
        rng = random.Random(4)
        for _ in range(100):
            with self.assertRaises(ValueError):
                self.protocol.decode(rng.randbytes(64))
        _,_,coded = self.protocol.pack(text="CRC protects failures")
        damaged = bytearray(coded[0])
        for i in range(12):
            damaged[i] ^= 0x55
        with self.assertRaises(ValueError):
            self.protocol.decode(damaged)

    def test_missing_conflicting_and_mixed_packets(self):
        _,packets,_ = self.protocol.pack(bits="10"*600)
        with self.assertRaises(ValueError):
            reassemble(packets[1:])
        altered = Packet(packets[0].encoding,packets[0].message_id,0,packets[0].total,"0"*USER_BITS)
        with self.assertRaises(ValueError):
            reassemble(packets+[altered])
        self.assertEqual(reassemble(packets+packets)["bits"],"10"*600)
        _,other,_ = self.protocol.pack(bits="01"*600)
        with self.assertRaises(ValueError):
            reassemble(packets+other)

    def test_capacity_boundary(self):
        self.assertEqual(len(self.protocol.pack(bits="0"*303)[1]),1)
        self.assertEqual(len(self.protocol.pack(bits="0"*304)[1]),2)
        self.assertEqual(len(self.protocol.pack(bits="0"*(255*304-1))[1]),255)
        with self.assertRaises(ValueError):
            self.protocol.pack(bits="0"*(255*304))


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()

    def test_short_long_and_tail(self):
        shots = [(0,49),(49,99),(99,549),(549,798)]
        segments = plan_segments(shots,self.cfg["embedding"])
        self.assertEqual([(s.start,s.end) for s in segments],[(49,99),(99,299),(299,499),(499,549),(549,749)])
        self.cfg["embedding"]["embed_tail"] = False
        self.assertEqual(len(plan_segments(shots,self.cfg["embedding"])),4)
        self.cfg["embedding"]["multiple_per_long_shot"] = False
        self.assertEqual(len(plan_segments(shots,self.cfg["embedding"])),3)

    def test_capacity_repeat_and_guard(self):
        segments = plan_segments([(0,500)],self.cfg["embedding"])
        self.assertEqual(capacity(segments,False)["maximum_unique_secret_bits"],911)
        self.assertEqual(capacity(segments,True)["maximum_unique_secret_bits"],303)
        self.cfg["embedding"]["boundary_guard_frames"] = 1
        self.assertEqual(plan_segments([(0,50)],self.cfg["embedding"]),[])

    def test_fallback_crosses_false_cuts(self):
        windows = list(candidates([(0,70),(70,200)],self.cfg))
        self.assertIn((0,100,"sliding"),windows)
        self.assertEqual(len({(a,b) for a,b,_ in windows}),len(windows))


class PayloadMetricTests(unittest.TestCase):
    def setUp(self):
        self.protocol = Protocol()
        self.secret = "10100100"*10
        _,_,codes = self.protocol.pack(bits=self.secret)
        self.code = codes[0]

    def measure(self,damaged):
        return measure(np.unpackbits(np.frombuffer(bytes(damaged),dtype=np.uint8)).astype(float)-.5,
                       self.secret,self.protocol)

    def test_ecc_corrects_payload_bits(self):
        damaged = bytearray(self.code)
        for i in range(6,14): damaged[i] ^= 0xff
        result = self.measure(damaged)
        self.assertTrue(result["ecc_applied"])
        self.assertEqual(result["payload_bit_accuracy"],1.0)

    def test_bad_overhead_does_not_zero_payload(self):
        damaged = bytearray(self.code)
        for i in list(range(6))+list(range(58,64)): damaged[i] ^= 0x55
        result = self.measure(damaged)
        self.assertFalse(result["ecc_applied"])
        self.assertEqual(result["payload_bits"],80)
        self.assertEqual(result["payload_bit_accuracy"],1.0)
        damaged[6] ^= 1
        result = self.measure(damaged)
        self.assertEqual(result["payload_bit_errors"],1)
        self.assertAlmostEqual(result["payload_bit_accuracy"],79/80)

    def test_excludes_last_packet_padding(self):
        secret = "10"*303+"0"
        _,_,codes = self.protocol.pack(bits=secret)
        rows = [measure(np.unpackbits(np.frombuffer(code,dtype=np.uint8)).astype(float)-.5,
                        secret[i*304:(i+1)*304],self.protocol) for i,code in enumerate(codes)]
        self.assertEqual(combine(rows)["payload_bits"],607)
        self.assertEqual(combine(rows)["payload_bit_accuracy"],1.0)


class MediaTests(unittest.TestCase):
    def test_hard_cut_timestamps_resize_and_audio(self):
        import av
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            info = {"width":96,"height":64,"rate":"24","time_base":"1/24000"}
            writer = VideoWriter(root/"video.mp4",info,0)
            for i in range(30):
                # VFR intervals, one hard cut. Test source timestamp preservation.
                array = np.full((64,96,3),20 if i<15 else 220,dtype=np.uint8)
                writer.write(array,i*1000+(i//10)*100,Fraction(1,24000))
            writer.close()
            with av.open(str(root/"audio.m4a"),"w") as out:
                stream = out.add_stream("aac",rate=48000)
                for start in range(0,61440,1024):
                    wave = np.sin(2*np.pi*440*np.arange(start,start+1024)/48000).astype(np.float32)[None]*.05
                    frame = av.AudioFrame.from_ndarray(wave,format="fltp",layout="mono")
                    frame.sample_rate = 48000
                    frame.pts = start
                    frame.time_base = Fraction(1,48000)
                    for packet in stream.encode(frame): out.mux(packet)
                for packet in stream.encode(): out.mux(packet)
            remux_audio(root/"video.mp4",root/"audio.m4a",root/"source.mp4")
            original = inspect_video(root/"source.mp4")
            self.assertEqual(original["audio_streams"],1)
            self.assertTrue(original["variable_frame_rate"])
            shots = detect_shots(root/"source.mp4",original,load_config()["scene"])
            self.assertEqual(shots,[(0,15),(15,30)])
            result = transcode(root/"source.mp4",root/"half.mp4",18,half=True)
            self.assertEqual((result["width"],result["height"],result["frames"],result["audio_streams"]),(48,32,30,1))
            before = [float(p*t) for _,p,t in frames(root/"source.mp4")]
            after = [float(p*t) for _,p,t in frames(root/"half.mp4")]
            np.testing.assert_allclose(after,before,atol=.0001)


if __name__ == "__main__":
    unittest.main()
