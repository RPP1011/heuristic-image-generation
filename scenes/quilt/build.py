"""Standalone generator and a separate edition with study thumbnails."""
import base64,gzip,io,json,tarfile,sys
from pathlib import Path

def packed(folder):
    chunks=sorted(Path(folder).glob('*.chunk'))
    return tarfile.open(fileobj=io.BytesIO(b''.join(p.read_bytes() for p in chunks)))

def parts():
    data=b''.join(p.read_bytes() for p in sorted(Path('../vector/model').glob('*.chunk')))
    return json.loads(gzip.decompress(data))[0]

def unpack():
    Path('parts.json').write_text(json.dumps(parts()))
    with tarfile.open('../settings/model.tgz') as f:
        Path('world.json').write_bytes(f.extractfile('world.json').read())
    with packed('checkpoint') as f:
        for name in ('registered','outlines','foreign'):
            Path(name+'.json').write_bytes(f.extractfile(name+'.json').read())
    with packed('../forms/checkpoint') as f:
        Path('sources.json').write_bytes(f.extractfile('sources.json').read())
    if '--photo' in sys.argv:
        with packed('../forms/checkpoint') as f:
            Path('shapes.json').write_bytes(f.extractfile('shapes.json').read())

def main():
    payload=dict(parts=parts(),prompts=json.loads(Path('prompts.json').read_text()))
    with tarfile.open('../settings/model.tgz') as f:
        payload['world']=json.load(f.extractfile('world.json'))
    with packed('checkpoint') as f:
        payload['outlines']=json.load(f.extractfile('outlines.json'))
        payload['registered']=json.load(f.extractfile('registered.json'))
        payload['credits']=json.load(f.extractfile('foreign.json'))
    with packed('../forms/checkpoint') as f:
        payload['credits'].update(json.load(f.extractfile('sources.json')))
    assert all('texture' not in v for bank in payload['outlines'].values() for v in bank)
    for name in ('../relations/model','../articulation/atlas'):
        p=Path(name+'.json')
        payload[p.stem]=json.loads(p.read_text())
    code='\n'.join(Path(k+'.js').read_text() for k in (
        '../vector/engine','../relations/planner','../relations/compose','../articulation/control',
        '../articulation/figure','../settings/environment','../forms/forms','quilt'))
    template=Path('viewer.html.in').read_text().replace('/*LIB*/',code)
    def save(f):
        data=json.dumps(payload,separators=(',',':')).replace('<',r'\u003c')
        Path(f+'.html').write_text(template.replace('/*DATA*/',data))
    save('quilt_studio')
    if '--studio-only' in sys.argv:return
    with packed('../forms/checkpoint') as f:
        payload['photos']=json.load(f.extractfile('shapes.json'))
    with packed('archive') as f:
        payload['detections']=json.load(f.extractfile('detections.json'))
        payload['scores']=json.load(f.extractfile('scores.json'))
        payload['records']=[json.loads(row) for row in f.extractfile('traces.jsonl')]
    with packed('previews') as f:
        payload['strips']={Path(m.name).stem:base64.b64encode(f.extractfile(m).read()).decode() for m in f}
    assert len(payload['strips'])==128 and len(payload['scores'])==1152
    save('quilt_study')

if __name__=='__main__':
    if '--unpack' in sys.argv:unpack()
    else:main()
