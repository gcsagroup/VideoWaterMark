"""CPU-only regression tests. No optimizer or training run is started."""
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from Pipeline.training.finetune import validation_count, load_segment, videos, units, main, shared_idle_ready
from Pipeline.core.planning import plan_segments
from Pipeline.core.media import VideoWriter, inspect_video, detect_shots
from vwm.shot_losses import temporal_losses
from vwm.shot_v4 import Watermarker, embed, extract
from vwm.attacks import codec_roundtrip

EMBED = dict(min_frames=50, max_frames=200, boundary_guard_frames=0,
             multiple_per_long_shot=True, embed_tail=True)
SCENE = dict(detector='adaptive', adaptive_threshold=3., min_content_val=15., window_width=2, downscale=2)

class FineTuneTests(unittest.TestCase):
    def test_thirty_minute_continuous_idle_and_freshness(self):
        row = dict(status='ok', idle=True, timestamp=2000, idle_seconds=1801)
        self.assertTrue(shared_idle_ready(row, 2010, 1800))
        for overrides, now in [({'idle_seconds': 1800}, 2010), ({'idle_seconds': 600}, 2010),
                               ({'idle': False}, 2010), ({'status': 'telemetry_error'}, 2010),
                               ({}, 2021), ({}, 2031), ({}, 1999)]:
            self.assertFalse(shared_idle_ready(dict(row, **overrides), now, 1800))

    def test_training_disabled_before_checkpoint_or_dataset_access(self):
        with patch('sys.argv', ['finetune.py', 'train']), \
             patch('Pipeline.training.finetune.yaml.safe_load', return_value={'training': {'enabled': False}}), \
             patch('Pipeline.training.finetune.validate_checkpoint') as validate:
            with self.assertRaisesRegex(RuntimeError, 'Training is disabled'):
                main()
            validate.assert_not_called()

    def test_segment_boundaries(self):
        for length, expected in [(49, []), (50, [50]), (199, [199]), (200, [200]),
                                 (201, [200]), (249, [200]), (250, [200, 50]),
                                 (500, [200, 200, 100]), (630, [200, 200, 200])]:
            self.assertEqual([s.frames for s in plan_segments([(0, length)], EMBED)], expected)
        result = plan_segments([(0, 30), (30, 280), (280, 329)], EMBED)
        self.assertEqual([(s.start, s.end) for s in result], [(30, 230), (230, 280)])

    def test_first_ten_percent(self):
        self.assertEqual([validation_count(n, .1) for n in [0, 1, 10, 30, 49]], [0, 1, 1, 3, 5])
        m = dict(videos=[dict(split='test', validation=True, segments=[]),
                         dict(split='test', validation=False, segments=[dict(frames=50)])])
        self.assertEqual(units(m, 'validation'), [])  # Do not replace an ineligible first video.
        self.assertEqual(len(units(m, 'test')), 1)

    def test_h264_decode_and_hard_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'shot.mp4'
            writer = VideoWriter(path, dict(rate='24000/1001', time_base='1001/24000', width=64, height=64), crf=18)
            for i in range(110):
                writer.write(np.full((64, 64, 3), 24 if i < 55 else 224, dtype=np.uint8), i, Fraction(1001, 24000))
            writer.close()
            info = inspect_video(path)
            shots = detect_shots(path, info, SCENE)
            self.assertEqual(shots, [(0, 55), (55, 110)])
            self.assertEqual(videos(Path(tmp)), [path])
            selected = plan_segments(shots, EMBED)[1]
            data = load_segment(dict(path=str(path)), selected.dict())
            self.assertEqual(tuple(data.shape), (55, 3, 64, 64))
            self.assertEqual(data.dtype, torch.uint8)
            data = data.float()/255
            self.assertGreater(float(data.mean()), .8)
            decoded = codec_roundtrip(data[:3][None], 23, 24000/1001)
            self.assertEqual(decoded.shape, data[:3][None].shape)

    def test_checkpoint_temporal_gradient_parity(self):
        torch.manual_seed(4)
        raw = torch.randn(3, 3, 32, 32) * .001
        flow = torch.zeros(3, 2, 16, 16)
        mask = torch.ones(3, 1, 16, 16)
        gradients = []
        values = []
        for use_checkpoint in (False, True):
            x = raw.clone().requires_grad_()
            previous = torch.randn(3, 32, 32, generator=torch.Generator().manual_seed(10)) * .001
            fn_args = (x, flow, mask, Fraction(24000, 1001), previous)
            result = checkpoint(temporal_losses, *fn_args, use_reentrant=False) if use_checkpoint else temporal_losses(*fn_args)
            loss = sum(result[k] for k in ('flow', 'screen', 'gain'))
            loss.backward()
            values.append(loss.detach()); gradients.append(x.grad)
        torch.testing.assert_close(values[0], values[1])
        torch.testing.assert_close(gradients[0], gradients[1])

    def test_fixed_512_and_chunk_parity(self):
        torch.set_num_threads(2)
        torch.manual_seed(5)
        cfg = dict(protocol='shot_v4_structured512', payload=512, height=32, flow_height=16,
                   min_psnr=38, fade_seconds=0., texture_floor=.5, chunk=1, checkpoint_mode='both')
        model = Watermarker(cfg).eval()
        x = torch.rand(4, 3, 32, 64)
        bits = torch.randint(0, 2, (512,)).float()
        flow = (torch.zeros(3, 2, 16, 32), torch.ones(3, 1, 16, 32))
        with torch.no_grad():
            a = embed(model, x, bits, Fraction(24000, 1001), flow)
            p = extract(model, a)
            model.config['chunk'] = 2
            b = embed(model, x, bits, Fraction(24000, 1001), flow)
            q = extract(model, b)
            self.assertEqual(tuple(p.shape), (512,))
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(p, q, atol=1e-5, rtol=1e-4)
            with self.assertRaises(ValueError):
                embed(model, x, bits[:511], 24, flow)

    def test_uint8_float_equivalence_and_bf16_backward(self):
        from train_shots_v4 import train_one
        from train_shots import quality_metrics
        from vwm.shot_losses import estimate_flow
        from vwm.training_guard import Curriculum
        torch.set_num_threads(2)
        torch.manual_seed(123)
        cfg = dict(protocol='shot_v4_structured512', payload=512, height=32, flow_height=16,
                   min_psnr=38, fade_seconds=0., texture_floor=.5, chunk=2,
                   checkpoint_mode='both', checkpoint_temporal=True, device='cpu')
        model = Watermarker(cfg)
        raw = torch.randint(0, 256, (50, 3, 32, 64), dtype=torch.uint8)
        normalized = raw.float()/255
        bits = torch.randint(0, 2, (512,)).float()
        flow = estimate_flow(raw, 16)
        reference_flow = estimate_flow(normalized, 16)
        for a,b in zip(flow, reference_flow):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        with torch.no_grad():
            a=embed(model,raw,bits,30,flow)
            b=embed(model,normalized,bits,30,flow)
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            for chunk in (1,7):
                qa=quality_metrics(raw,a,*flow,30,chunk)
                qb=quality_metrics(normalized,b,*flow,30,chunk)
                for key in qa:
                    self.assertAlmostEqual(qa[key],qb[key],places=7)
        del a,b
        gradients=[]
        for frames in (raw,normalized):
            class NoUpdate:
                def zero_grad(self, **kwargs): model.zero_grad(**kwargs)
                def step(self): pass
            with patch('train_shots_v4.random.random',return_value=0.), \
                 patch('train_shots_v4.random.choice',side_effect=[.75,28]):
                row,_=train_one(model,NoUpdate(),frames,bits,30,1,
                    SimpleNamespace(**cfg),Curriculum(stage=3,quality=1.),flow)
            gradients.append([p.grad.clone() for p in model.parameters() if p.grad is not None])
            self.assertTrue(np.isfinite(row['loss']))
        for a,b in zip(*gradients):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        del gradients
        model.config['mixed_precision']='bf16'
        with patch('train_shots_v4.random.random',return_value=0.), \
             patch('train_shots_v4.random.choice',side_effect=[.75,28]):
            row,_=train_one(model,NoUpdate(),raw,bits,30,1,
                SimpleNamespace(**cfg),Curriculum(stage=3,quality=1.),flow)
        self.assertTrue(np.isfinite(row['loss']))
        self.assertGreater(row['grad_norm'],0)
        for module in (model.embedder,model.extractor):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in module.parameters() if p.grad is not None))

    def test_full_backward_without_parameter_update(self):
        from train_shots_v4 import train_one
        from vwm.training_guard import Curriculum
        torch.set_num_threads(2)
        torch.manual_seed(12)
        cfg = dict(protocol='shot_v4_structured512', payload=512, height=32, flow_height=16,
                   min_psnr=38, fade_seconds=0., texture_floor=.5, chunk=2,
                   checkpoint_mode='both', checkpoint_temporal=True, device='cpu')
        model = Watermarker(cfg)
        class NoUpdate:
            def zero_grad(self, **kwargs):
                model.zero_grad(**kwargs)
            def step(self):
                pass  # Deliberately no optimizer and no parameter mutation.
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        x = torch.rand(4, 3, 32, 64)
        bits = torch.randint(0, 2, (512,)).float()
        flow = (torch.zeros(3, 2, 16, 32), torch.ones(3, 1, 16, 32))
        with torch.autograd.graph.save_on_cpu(pin_memory=False):
            row, _ = train_one(model, NoUpdate(), x, bits, Fraction(24000, 1001), 0,
                               SimpleNamespace(**cfg), Curriculum(stage=0, quality=1.), flow)
        self.assertGreater(row['grad_norm'], 0)
        for name, p in model.named_parameters():
            torch.testing.assert_close(p, before[name], atol=0, rtol=0)
        for module in (model.embedder, model.extractor):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))

if __name__ == '__main__':
    unittest.main()
