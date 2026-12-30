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
    with packed('../quilt/checkpoint') as f:
        for name in ('registered','outlines','foreign'):
            Path(name+'.json').write_bytes(f.extractfile(name+'.json').read())
    with packed('../forms/checkpoint') as f:
        Path('sources.json').write_bytes(f.extractfile('sources.json').read())
    with packed('checkpoint') as f:
        for name in ('views','credits'):
            Path(name+'.json').write_bytes(f.extractfile(name+'.json').read())

def main():
    payload=dict(evidence=json.loads(Path('../grounding/evidence.json').read_text()),parts=parts(),prompts=json.loads(Path('prompts.json').read_text()))
    with tarfile.open('../settings/model.tgz') as f:
        payload['world']=json.load(f.extractfile('world.json'))
    with packed('checkpoint') as f:
        payload['views']=json.load(f.extractfile('views.json'))
        payload['credits']=json.load(f.extractfile('credits.json'))
    for name in ('../relations/model','../articulation/atlas'):
        p=Path(name+'.json')
        payload[p.stem]=json.loads(p.read_text())
    code='\n'.join(Path(k+'.js').read_text() for k in (
        '../vector/engine','../relations/planner','../relations/compose','../articulation/control',
        '../articulation/figure','../settings/environment','../forms/forms','../quilt/quilt','../grounding/ground','views'))
    template=Path('viewer.html.in').read_text().replace('/*LIB*/',code)
    def save(f):
        data=json.dumps(payload,separators=(',',':')).replace('<',r'\u003c')
        Path(f+'.html').write_text(template.replace('/*DATA*/',data))
    save('view_studio')
    if '--studio-only' in sys.argv:return
    with packed('../quilt/checkpoint') as f:
        payload['outlines']=json.load(f.extractfile('outlines.json'))
        payload['registered']=json.load(f.extractfile('registered.json'))
        payload['credits'].update(json.load(f.extractfile('foreign.json')))
    with packed('../forms/checkpoint') as f:
        payload['credits'].update(json.load(f.extractfile('sources.json')))
    with packed('archive') as f:
        payload['detections']=json.load(f.extractfile('detections.json'))
        payload['scores']=json.load(f.extractfile('scores.json'))
        payload['records']=[json.loads(row) for row in f.extractfile('traces.jsonl')]
    with packed('previews') as f:
        payload['strips']={Path(m.name).stem:base64.b64encode(f.extractfile(m).read()).decode() for m in f}
    assert len(payload['strips'])==128 and len(payload['scores'])==768
    save('view_study')

if __name__=='__main__':
    if '--unpack' in sys.argv:unpack()
    else:main()
