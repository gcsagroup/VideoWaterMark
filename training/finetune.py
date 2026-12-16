"""Independent V4 video fine-tune: prepare on CPU, then train after idle gate."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import av
import yaml
from Pipeline.core.media import detect_shots, inspect_video, frames as video_frames
from Pipeline.core.planning import plan_segments

SUFFIXES = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}

def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def videos(root):
    return sorted((p for p in Path(root).rglob('*') if p.is_file() and p.suffix.lower() in SUFFIXES),
                  key=lambda p: p.relative_to(root).as_posix())

def validation_count(n, fraction):
    if not 0 < fraction <= 1:
        raise ValueError('validation_fraction must be in (0, 1]')
    return min(n, max(1, math.ceil(n * fraction))) if n else 0

def validate_checkpoint(path):
    import torch
    from vwm.shot_v4 import Watermarker
    saved = torch.load(path, map_location='cpu', weights_only=True)
    config = saved['config']
    if config.get('payload') != 512 or config.get('protocol') != 'shot_v4_structured512':
        raise ValueError('Expected fixed 512-bit V4 weights')
    if config.get('min_psnr', 0) < 35:
        raise ValueError('Checkpoint does not preserve the PSNR requirement')
    model = Watermarker(config)
    model.load_state_dict(saved['model'], strict=True)
    return dict(path=str(path), sha256=sha(path), epoch=saved.get('epoch'),
                parameters=model.counts(), config=config)

def prepare(cfg):
    import cv2
    cv2.setNumThreads(cfg['training'].get('cpu_threads', 4))
    out = Path(cfg['run_dir'])
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / 'finetune_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != cfg:
        raise ValueError('Run directory belongs to another config; choose a new run_dir')
    dump(config_path, cfg)
    result = dict(complete=False, created=time.time(), config=cfg, videos=[], missing=[], errors=[])
    for dataset, root in cfg['datasets'].items():
        for split in ('train', 'test'):
            paths = videos(Path(root) / split)
            if not paths:
                result['missing'].append(str(Path(root) / split))
            nval = validation_count(len(paths), cfg['training']['validation_fraction'])
            for i, path in enumerate(paths):
                stat = path.stat()
                fingerprint = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                   scene=cfg['scene'], embedding=cfg['embedding'])
                key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
                cache = out / 'manifest_cache' / (key + '.json')
                try:
                    if cache.exists():
                        row = json.loads(cache.read_text())
                    else:
                        with av.open(str(path)) as c:
                            ctx = c.streams.video[0].codec_context
                            color = dict(transfer=ctx.color_trc, primaries=ctx.color_primaries,
                                         pix_fmt=ctx.format.name)
                        if color['transfer'] in (16, 18) or '10' in color['pix_fmt'] or '12' in color['pix_fmt']:
                            raise ValueError('PQ/HLG needs an explicit HDR preprocessing policy')
                        info = inspect_video(path)
                        if info['variable_frame_rate']:
                            raise ValueError('VFR requires explicit normalization before training')
                        if info['width'] % 2 or info['height'] % 2:
                            raise ValueError('Odd dimensions unsupported by H264 training attack')
                        shots = detect_shots(path, info, cfg['scene'])
                        segments = [s.dict() for s in plan_segments(shots, cfg['embedding'])]
                        row = dict(**fingerprint, sha256=sha(path), info=info, color=color,
                                   shots=shots, segments=segments,
                                   discarded_frames=info['frames']-sum(s['frames'] for s in segments))
                        dump(cache, row)
                    row.update(dataset=dataset, split=split, validation=split == 'test' and i < nval)
                    result['videos'].append(row)
                    print(f"prepare {dataset}/{split} {i+1}/{len(paths)} {path.name}: {len(row['segments'])} units", flush=True)
                except Exception as e:
                    result['errors'].append(dict(path=str(path), error=str(e)))
                dump(out / 'manifest.partial.json', result)
    train_hashes = {v['sha256'] for v in result['videos'] if v['split'] == 'train'}
    for v in result['videos']:
        if v['split'] == 'test' and v['sha256'] in train_hashes:
            result['errors'].append(dict(path=v['path'], error='Exact file also present in train'))
    result['summary'] = {}
    for dataset in cfg['datasets']:
        result['summary'][dataset] = {}
        for split in ('train', 'validation', 'test'):
            selected = [v for v in result['videos'] if v['dataset'] == dataset and
                        (v['validation'] if split == 'validation' else v['split'] == split)]
            result['summary'][dataset][split] = dict(videos=len(selected),
                eligible_videos=sum(bool(v['segments']) for v in selected),
                segments=sum(len(v['segments']) for v in selected))
            if selected and not any(v['segments'] for v in selected):
                result['errors'].append(dict(dataset=dataset, split=split, error='No eligible segments'))
    result['complete'] = not result['missing'] and not result['errors']
    dump(out / 'manifest.json', result)
    print(json.dumps({k: result[k] for k in ('complete', 'summary', 'missing', 'errors')}, ensure_ascii=False), flush=True)
    return result

def load_segment(video, segment):
    import numpy as np
    import torch
    # Allocate once in uint8; no list + stack + full FP32 clip coexistence.
    arrays = None
    count = 0
    for index, (array, _, _) in enumerate(video_frames(video['path'])):
        if index >= segment['end']:
            break
        if index >= segment['start']:
            if arrays is None:
                arrays = np.empty((segment['frames'], *array.shape), dtype=np.uint8)
            arrays[count] = array
            count += 1
    if count != segment['frames']:
        raise ValueError('Decoded segment length changed')
    return torch.from_numpy(arrays).permute(0, 3, 1, 2)


def units(manifest, split):
    return [(v, s) for v in manifest['videos']
            if (v['validation'] if split == 'validation' else v['split'] == split)
            for s in v['segments']]

def shared_idle_ready(row, now, required):
    return (row.get('status') == 'ok' and row.get('idle') is True and
            0 <= now-row.get('timestamp', 0) <= 20 and
            row.get('idle_seconds', 0) > required)

def wait_idle(out, wait, required=1800):
    from resource_watch import sample
    start = previous = None
    while True:
        # Reuse the passive 10-second sampler's continuous history, never two
        # sparse heartbeat observations. Its legacy `ready` flag is not used.
        try:
            shared = json.loads((ROOT / 'logs/autopilot/resource_status.json').read_text())
        except (OSError, ValueError):
            shared = {}
        row = sample()
        if shared_idle_ready(shared, time.time(), required) and row['idle']:
            dump(out / 'resource_gate.json', dict(row, idle_seconds=shared['idle_seconds'],
                                                required_idle_seconds=required, source='passive_sampler'))
            return
        now = time.monotonic()
        if previous is None or now - previous > 20 or not row['idle']:
            start = None
        previous = now
        if row['idle'] and start is None:
            start = now
        row['idle_seconds'] = 0 if start is None else now-start
        dump(out / 'resource_gate.json', row)
        if row['idle_seconds'] > required:
            if sample()['idle']:
                return
            start = None
        if not wait:
            raise RuntimeError(f'Resource gate requires >{required} continuous idle seconds; use --wait-idle')
        time.sleep(9)

def snapshot(out):
    target = out / 'source_snapshot'
    if target.exists():
        raise ValueError('Existing source snapshot; use another run_dir for a new training run')
    target.mkdir()
    for p in ROOT.glob('*.py'):
        shutil.copy2(p, target / p.name)
    for name in ('vwm', 'Pipeline', 'core', 'training'):
        for p in (ROOT / name).rglob('*.py'):
            if any(x in {'.venv', '__pycache__', 'test_dataset'} for x in p.relative_to(ROOT / name).parts):
                continue
            dest = target / p.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    dump(out / 'source_hashes.json', {str(p.relative_to(target)): sha(p) for p in target.rglob('*.py')})

def evaluate(model, manifest, split, args, output):
    import numpy as np
    import torch
    from vwm.shot_v4 import embed, extract
    from vwm.shot_losses import estimate_flow
    from vwm.attacks import codec_roundtrip, resize_video
    from train_shots import quality_metrics
    from vwm.frame_memory import release_memory
    from Pipeline.core.protocol import Protocol
    from Pipeline.core.payload_metrics import measure, combine
    protocol = Protocol()
    rows = []
    model.eval()
    with torch.no_grad():
        for v, s in units(manifest, split):
            seed = int(hashlib.sha256(f"{v['sha256']}:{s['start']}:20261010".encode()).hexdigest()[:16], 16)
            rng = random.Random(seed)
            secret = ''.join(str(rng.randrange(2)) for _ in range(303))
            _, _, coded = protocol.pack(bits=secret)
            bits = torch.tensor(np.unpackbits(np.frombuffer(coded[0], dtype=np.uint8)), dtype=torch.float32)
            x = load_segment(v, s)
            fps = Fraction(v['info']['rate'])
            flow = estimate_flow(x, args.flow_height)
            y = embed(model, x, bits, fps, flow).cpu()
            row = dict(dataset=v['dataset'], video=v['path'], segment=s,
                       quality=quality_metrics(x, y, *flow, fps, args.chunk), attacks={})
            for attack in ('quant', 'codec', 'half', 'half_codec'):
                received = resize_video(y[None], .5) if attack.startswith('half') else y[None]
                received = (received.clamp(0, 1)*255).round()/255
                if 'codec' in attack:
                    received = codec_roundtrip(received, 23, fps)
                logits = extract(model, received[0]).cpu().numpy()
                row['attacks'][attack] = measure(logits, secret, protocol)
                del received
            rows.append(row)
            dump(output.with_suffix('.partial.json'), dict(records=rows))
            print(f"{output.stem}: {len(rows)}/{len(units(manifest, split))} {v['path']} {s['start']}:{s['end']}", flush=True)
            del x, y, flow, bits, logits
            release_memory()
    report = dict(split=split, scoring='303 secret bits; RS correction attempted; raw payload on ECC failure; known sender windows',
                  records=rows, summary={})
    for name in ['all'] + list(manifest['config']['datasets']):
        subset = [r for r in rows if name == 'all' or r['dataset'] == name]
        report['summary'][name] = {a: combine([r['attacks'][a] for r in subset])
                                   for a in ('quant', 'codec', 'half', 'half_codec')}
    report['quality_gates_passed'] = bool(rows) and all(r['quality']['psnr'] >= 35 and
        r['quality']['flow_rms_8bit'] <= 1 and r['quality']['screen_rms_8bit'] <= 1.5 and
        r['quality']['flow_coverage'] >= .2 for r in rows)
    dump(output, report)
    return report

def train(cfg, manifest, wait, resume=False, start_now=False):
    import fcntl
    out = Path(cfg['run_dir'])
    if not manifest['complete']:
        raise RuntimeError('Dataset manifest incomplete; no training started')
    with (ROOT / 'logs' / 'multidomain_finetune.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dump(out / 'status.json', dict(status='waiting_for_idle'))
        if start_now:
            # Explicit user override of the duration, not of live resource checks.
            from resource_watch import sample
            live = sample()
            if not live['idle']:
                raise RuntimeError('Immediate start requires currently idle resources')
            dump(out / 'resource_gate.json', dict(live, source='explicit_user_start_now',
                 required_idle_seconds=0, configured_idle_seconds=cfg['training'].get('idle_seconds', 1800)))
        else:
            wait_idle(out, wait, cfg['training'].get('idle_seconds', 1800))
        # Recheck dataset inventory and source fingerprints after a potentially long wait.
        for name, root in cfg['datasets'].items():
            for split in ('train', 'test'):
                actual = {str(p) for p in videos(Path(root) / split)}
                recorded = {v['path'] for v in manifest['videos'] if v['dataset'] == name and v['split'] == split}
                if actual != recorded:
                    raise RuntimeError('Dataset inventory changed; run prepare again')
        for v in manifest['videos']:
            stat = Path(v['path']).stat()
            if (stat.st_size, stat.st_mtime_ns) != (v['size'], v['mtime_ns']):
                raise RuntimeError('Dataset source changed; run prepare again')
        if not resume:
            snapshot(out)
        elif not (out / 'latest.pt').exists():
            raise ValueError('Resume requires latest.pt from a completed epoch')
        import torch
        import numpy as np
        from train import seed_all
        from train_epochs import atomic_save
        from train_shots_v4 import train_one
        from vwm.frame_memory import release_memory
        from vwm.shot_v4 import Watermarker
        from vwm.training_guard import Curriculum, collapse_reason
        t = cfg['training']
        seed_all(t['seed'])
        torch.set_num_threads(t['cpu_threads'])
        saved = torch.load(cfg['checkpoint'], map_location='cpu', weights_only=False)
        config = dict(saved['config'])
        config.update(chunk=t['chunk'], checkpoint_mode=t['checkpoint_mode'], device='cuda',
                      host_height=0, height=360, payload=512, lr=t['lr'], checkpoint_temporal=True,
                      run_id=out.name, epochs=t['epochs'], mixed_precision=t.get('mixed_precision', 'none'))
        model = Watermarker(config).to('cuda')
        model.load_state_dict(saved['model'], strict=True)
        del saved
        optimizer = torch.optim.AdamW(model.parameters(), lr=t['lr'])
        args = SimpleNamespace(**config)
        curriculum = Curriculum(stage=t['attack_stage'], quality=t['quality_scale'])
        dump(out / 'status.json', dict(status='running', phase='initialization'))
        dump(out / 'provenance.json', dict(checkpoint=cfg['checkpoint'], checkpoint_sha256=sha(cfg['checkpoint']),
             config=config, fresh_optimizer=True, baseline_epoch=35, validation_overlaps_final_test=True))
        step = 0
        recent = []
        start_epoch = 1
        if resume:
            state = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
            identity = [{k: v[k] for k in ('path', 'sha256', 'segments', 'split', 'validation')} for v in manifest['videos']]
            old_identity = json.loads((out / 'manifest.identity.json').read_text())
            source_hashes = json.loads((out / 'source_hashes.json').read_text())
            changed_sources = [p for p, digest in source_hashes.items() if not (ROOT / p).exists() or sha(ROOT / p) != digest]
            if (state['config'] != config or identity != old_identity or changed_sources or
                    state['manifest_sha256'] != sha(out / 'manifest.identity.json')):
                raise ValueError('Resume configuration/data mismatch')
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            step, recent = state['step'], state['recent']
            random.setstate(state['python_rng'])
            np.random.set_state(state['numpy_rng'])
            torch.set_rng_state(state['torch_rng'])
            torch.cuda.set_rng_state_all(state['cuda_rng'])
            epoch = state['epoch']
            del state
            # Epoch checkpoint precedes validation, so a failed validation is rerun.
            if not (out / f'validation_epoch_{epoch:03d}.json').exists():
                evaluate(model, manifest, 'validation', args, out / f'validation_epoch_{epoch:03d}.json')
            start_epoch = epoch+1
        else:
            identity = [{k: v[k] for k in ('path', 'sha256', 'segments', 'split', 'validation')} for v in manifest['videos']]
            dump(out / 'manifest.identity.json', identity)
            evaluate(model, manifest, 'validation', args, out / 'baseline_validation.json')
        for epoch in range(start_epoch, t['epochs']+1):
            selected = units(manifest, 'train')
            random.Random(t['seed']+epoch).shuffle(selected)
            for v, s in selected:
                x = load_segment(v, s)
                bits = torch.randint(0, 2, (512,)).float()
                dump(out / 'status.json', dict(status='running', phase='training_step',
                     epoch=epoch, step=step, next_step=step+1, video=v['path'], segment=s))
                torch.cuda.reset_peak_memory_stats()
                row, attack = train_one(model, optimizer, x, bits, Fraction(v['info']['rate']), epoch, args, curriculum)
                row['peak_cuda_allocated_gib'] = torch.cuda.max_memory_allocated()/1024**3
                row['peak_cuda_reserved_gib'] = torch.cuda.max_memory_reserved()/1024**3
                row['mixed_precision'] = config['mixed_precision']
                step += 1
                row.update(epoch=epoch, step=step, dataset=v['dataset'], video=v['path'], segment=s, attack=attack)
                with (out / 'steps.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n')
                print(json.dumps(row), flush=True)
                dump(out / 'status.json', dict(status='running', phase='training', epoch=epoch, step=step))
                recent.append(row)
                recent = recent[-50:]
                reason = collapse_reason(recent, step)
                if reason:
                    atomic_save(dict(model=model.state_dict(), config=config, epoch=epoch,
                                     step=step, reason=reason, recent=recent), out / 'collapse_diagnostic.pt')
                    raise RuntimeError(reason)
                del x, bits
                optimizer.zero_grad(set_to_none=True)
                release_memory()
            state = dict(model=model.state_dict(), config=config, epoch=epoch, step=step,
                         optimizer=optimizer.state_dict(), recent=recent,
                         manifest_sha256=sha(out / 'manifest.identity.json'),
                         python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                         torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
            atomic_save(state, out / f'epoch_{epoch:03d}.pt')
            atomic_save(state, out / 'latest.pt')
            evaluate(model, manifest, 'validation', args, out / f'validation_epoch_{epoch:03d}.json')
        atomic_save(dict(model=model.state_dict(), config=config, epoch=t['epochs'], step=step), out / 'final_weights.pt')
        evaluate(model, manifest, 'test', args, out / 'full_test.json')
        dump(out / 'status.json', dict(status='complete', epochs=t['epochs'], steps=step))

def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('mode', choices=['inspect', 'prepare', 'train'])
    p.add_argument('--config', default=str(ROOT / 'configs/finetune.yaml'))
    p.add_argument('--wait-idle', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--start-now', action='store_true', help='Explicit user-authorized duration override; still checks live idle resources')
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding='utf-8'))
    if a.mode == 'train' and not cfg['training'].get('enabled', False):
        raise RuntimeError('Training is disabled in YAML')
    if cfg['training']['epochs'] < 1 or cfg['training']['lr'] <= 0:
        raise ValueError('Invalid epochs/lr')
    out = Path(cfg['run_dir'])
    try:
        checkpoint = validate_checkpoint(cfg['checkpoint'])
        dump(out / 'checkpoint_inspection.json', checkpoint)
        if a.mode == 'inspect':
            print(json.dumps(checkpoint, indent=2))
            return
        manifest = prepare(cfg)
        if a.mode == 'train':
            (ROOT / 'logs').mkdir(exist_ok=True)
            train(cfg, manifest, a.wait_idle, a.resume, a.start_now)
        else:
            dump(out / 'status.json', dict(status='prepared' if manifest['complete'] else 'waiting_for_data'))
    except Exception as e:
        dump(out / 'status.json', dict(status='failed', error=repr(e)))
        raise

if __name__ == '__main__':
    main()
