"""Exact fine-tune attack/scoring benchmark; separate from encoded-file tests."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import json
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from Pipeline.core.common import load_config
from Pipeline.core.model_runtime import Runtime
from Pipeline.training.finetune import evaluate, sha, dump

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--config', default=str(ROOT/'Pipeline/config.yaml'))
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--split',choices=['validation','test'],default='test')
    a=p.parse_args()
    if a.output.exists() or a.output.with_suffix('.partial.json').exists():
        raise FileExistsError(a.output)
    m=json.loads(a.manifest.read_text())
    if not m['complete'] or m['errors'] or m['missing']:raise ValueError('Incomplete manifest')
    cfg=load_config(a.config)
    if cfg['scene']!=m['config']['scene'] or any(cfg['embedding'][k]!=v for k,v in m['config']['embedding'].items()):
        raise ValueError('Scene/segment configuration differs from benchmark manifest')
    for v in m['videos']:
        if v['split']=='test' and sha(v['path'])!=v['sha256']:raise ValueError('Dataset changed')
    runtime=Runtime(cfg)
    report=evaluate(runtime.model,m,a.split,SimpleNamespace(**runtime.model.config),a.output)
    report['model']=runtime.provenance
    report['manifest_sha256']=sha(a.manifest)
    report['validation_overlaps_final_test']=True
    dump(a.output,report)
if __name__=='__main__':main()
