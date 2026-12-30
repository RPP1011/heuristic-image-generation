"""Bundle the public study and its credits. No packages or model inference."""
from pathlib import Path
import base64
import json
import gzip
import tarfile
import io
import argparse


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--local',action='store_true')
    args=parser.parse_args()
    if args.local:
        read=lambda k:Path(k).read_bytes()
    else:
        data=tarfile.open('results.tgz')
        read=lambda k:data.extractfile(k).read()
    vector=Path('../vector/model')
    if vector.exists():
        _,authors=json.loads(gzip.decompress(b''.join((vector/f'part{i}.chunk').read_bytes() for i in range(2))))
    else:
        authors=json.loads(Path('credits.json').read_text())
    prompts=json.loads(Path('prompts.json').read_text())
    plans=json.loads(read('caption_draws.json'))
    scores=json.loads(read('caption_scores.json'))
    sheets={}
    if not args.local:
        raw=b''.join(p.read_bytes() for p in sorted(Path('previews').glob('*.chunk')))
        panels=tarfile.open(fileobj=io.BytesIO(raw))
    for p in plans:
        k=p['key']
        name=f'sheets/{k}.webp'
        pix=Path(name).read_bytes() if args.local else panels.extractfile(name).read()
        sheets[k]=base64.b64encode(pix).decode()
    ids={str(k) for p in plans for a in p.get('program',[]) for k in a['ids']}
    payload=dict(prompts=prompts,plans=plans,scores=scores,sheets=sheets,credits={i:authors[i] for i in sorted(ids)})
    script=json.dumps(payload,separators=(',',':')).replace('<',r'\u003c')
    Path('surface_study.html').write_text(Path('study.html.in').read_text().replace('/*PAYLOAD*/',script))


if __name__=='__main__':
    main()
