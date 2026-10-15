import json
import struct
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from Pipeline.core.file_watermark import TAG, append_uuid, read_layers, serialize
from Pipeline.core.media import VideoWriter, frames, remux_audio
from Pipeline.core.protocol import Protocol


class FileLayerTests(unittest.TestCase):
    def test_switches_text_bits_and_video_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'source.mp4'
            writer = VideoWriter(source,dict(width=32,height=32,rate='24',time_base='1/24000'),18)
            for i in range(3):
                writer.write(np.full((32,32,3),i*70,dtype=np.uint8),i*1000,Fraction(1,24000))
            writer.close()
            reference = [x[0] for x in frames(source)]
            for text in ('水印测试',None):
                bits,packets,_ = Protocol().pack(text=text) if text else Protocol().pack(bits='101000')
                value = serialize(bits,text,'UTF-8',packets[0].message_id)
                for meta, binary in ((False,False),(True,False),(False,True),(True,True)):
                    dest = root/f'{text is None}_{meta}_{binary}.mp4'
                    remux_audio(source,source,dest,False,metadata={TAG:value} if meta else None)
                    if binary:
                        append_uuid(dest,value)
                        with self.assertRaises(ValueError):append_uuid(dest,value)
                    result = read_layers(dest)
                    for key,enabled in (('metadata',meta),('uuid',binary)):
                        self.assertEqual(result[key]['status'],'found' if enabled else 'not_found')
                        if enabled:self.assertEqual(result[key]['payload'],json.loads(value))
                    self.assertFalse(result['conflict'])
                    for a,b in zip(reference,frames(dest),strict=True):np.testing.assert_array_equal(a,b[0])

    def test_conflict_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source.mp4'
            writer=VideoWriter(source,dict(width=32,height=32,rate='24',time_base='1/24000'),18)
            writer.write(np.zeros((32,32,3),dtype=np.uint8),0,Fraction(1,24000));writer.close()
            values=[]
            for secret in ('010','100'):
                bits,packets,_=Protocol().pack(bits=secret)
                values.append(serialize(bits,None,'Data',packets[0].message_id))
            out=Path(tmp)/'conflict.mp4'
            remux_audio(source,source,out,False,metadata={TAG:values[0]})
            append_uuid(out,values[1])
            self.assertTrue(read_layers(out)['conflict'])

    def test_malformed_and_conflicting_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'broken.mp4'
            p.write_bytes(struct.pack('>I4s',100,b'uuid'))
            self.assertEqual(read_layers(p)['uuid']['status'],'invalid')
            bits,packets,_=Protocol().pack(bits='010')
            value=serialize(bits,None,'Data',packets[0].message_id)
            p.write_bytes(struct.pack('>I4s',0,b'ftyp'))
            with self.assertRaises(ValueError):append_uuid(p,value)
            bad=json.loads(value);bad['bits']='abc'
            with self.assertRaises(ValueError):append_uuid(p,json.dumps(bad))
