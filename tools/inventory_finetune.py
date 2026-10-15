"""Read-only metadata inventory; run on the dataset host."""
from pathlib import Path
import av
import json
import sys

def inventory():
    rows = []
    for name in ['SFV+HDR Dataset', 'hunyuan_i2v', 'REDS Video Dataset', 'Synthesis Video Dataset']:
        for split in ['train', 'test']:
            root = Path('/home/makomiki/DataSet') / name / split
            files = sorted(p for p in root.rglob('*') if p.suffix.lower() in {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'})
            props = []
            for p in files:
                try:
                    with av.open(str(p)) as c:
                        s = c.streams.video[0]
                        x = s.codec_context
                        props.append(dict(path=str(p), width=x.width, height=x.height,
                                          frames=s.frames, rate=str(s.average_rate), transfer=x.color_trc,
                                          primaries=x.color_primaries, pix_fmt=x.format.name))
                except Exception as e:
                    props.append(dict(path=str(p), error=str(e)))
            rows.append(dict(dataset=name, split=split, count=len(files), videos=props))
    return rows

if __name__ == '__main__':
    rows = inventory()
    if '--summary' in sys.argv:
        rows = [dict(dataset=r['dataset'], split=r['split'], count=r['count'],
                     errors=[v for v in r['videos'] if 'error' in v]) for r in rows]
    print(json.dumps(rows, indent=2))
