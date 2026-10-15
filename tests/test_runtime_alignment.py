import tempfile
import unittest
import numpy as np
import torch
from Pipeline.core.model_runtime import Runtime
from Pipeline.core.protocol import Protocol
from Pipeline.core.common import load_config
from vwm.shot_v4 import Watermarker,embed,extract

class AlignmentTests(unittest.TestCase):
    def test_defaults(self):
        cfg=load_config()
        self.assertTrue(cfg['model']['checkpoint'].endswith('weights/final_weights.pt'))
        self.assertEqual(cfg['embedding']['min_frames'],50)
        self.assertTrue(cfg['embedding']['embed_tail'])
        self.assertTrue(cfg['embedding']['repeat_message'])
        self.assertEqual(cfg['model']['chunk_frames'],1)

    def test_bf16_embedding_and_extraction_parity(self):
        torch.set_num_threads(2);torch.manual_seed(19)
        cfg=dict(protocol='shot_v4_structured512',payload=512,height=32,flow_height=16,
                 min_psnr=38,fade_seconds=.15,texture_floor=.5,chunk=1,mixed_precision='bf16')
        runtime=Runtime.__new__(Runtime)
        runtime.model=Watermarker(cfg).eval();runtime.device='cpu'
        runtime.cfg={'model':{'minimum_available_memory_mb':0}}
        arrays=np.random.default_rng(12).integers(0,256,(50,32,64,3),dtype=np.uint8)
        _,_,codes=Protocol().pack(bits='10101'*60+'001')
        bits=torch.tensor(np.unpackbits(np.frombuffer(codes[0],dtype=np.uint8)).copy()).float()
        with tempfile.TemporaryDirectory() as tmp,torch.inference_mode():
            got=runtime.embed(arrays,codes[0],24,tmp)
            raw=torch.from_numpy(arrays).permute(0,3,1,2)
            expected=embed(runtime.model,raw,bits,24)
            quant=(expected*255).round().byte().permute(0,2,3,1).numpy()
            np.testing.assert_array_equal(got,quant)
            features=np.concatenate([runtime.features(got[i:i+1]) for i in range(len(got))])
            actual=runtime.aggregate(features)
            reference=extract(runtime.model,torch.from_numpy(got).permute(0,3,1,2).float()/255).numpy()
            np.testing.assert_array_equal(actual,reference)
