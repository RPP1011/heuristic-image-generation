"""Build the offline viewer with no external dependencies."""
import base64,io,json,tarfile,sys
from pathlib import Path
sys.path.append('../relations')
from unpack import model

def packed(folder):
    chunks=sorted(Path(folder).glob('*.chunk'))
    return tarfile.open(fileobj=io.BytesIO(b''.join(p.read_bytes() for p in chunks)))

def unpack_settings():
    with tarfile.open('../settings/model.tgz') as f:
        Path('world.json').write_bytes(f.extractfile('world.json').read())
    with packed('checkpoint') as f:
        for k in ('shapes.json','sources.json'):
            Path(k).write_bytes(f.extractfile(k).read())

def main():
    (parts,credits),tex=model()
    payload=dict(parts=parts,credits=credits,textures=json.loads(tex))
    with tarfile.open('../settings/model.tgz') as f:
        payload['world']=json.load(f.extractfile('world.json'))
    with packed('checkpoint') as f:
        payload['shapes']=json.load(f.extractfile('shapes.json'))
        payload['credits'].update(json.load(f.extractfile('sources.json')))
    payload['prompts']=json.loads(Path('prompts.json').read_text())
    for name in ('../relations/model','../articulation/atlas'):
        p=Path(name+'.json')
        payload[p.stem]=json.loads(p.read_text())
    with tarfile.open('study.tgz') as f:
        payload['detections']=json.load(f.extractfile('detections.json'))
        payload['scores']=json.load(f.extractfile('scores.json'))
        payload['records']=[json.loads(row) for row in f.extractfile('traces.jsonl')]
    chunks=sorted(Path('previews').glob('*.chunk'))
    with tarfile.open(fileobj=io.BytesIO(b''.join(p.read_bytes() for p in chunks))) as f:
        payload['strips']={Path(m.name).stem:base64.b64encode(f.extractfile(m).read()).decode() for m in f}
    assert len(payload['strips'])==128 and len(payload['scores'])==768
    code='\n'.join(Path(k+'.js').read_text() for k in (
        '../vector/engine','../surface_parts/surface','../relations/planner','../relations/compose',
        '../articulation/control','../articulation/figure','../settings/environment','forms'))
    data=json.dumps(payload,separators=(',',':')).replace('<',r'\u003c')
    template=Path('viewer.html.in').read_text()
    Path('form_studio.html').write_text(template.replace('/*LIB*/',code).replace('/*DATA*/',data))

if __name__=='__main__':
    if '--unpack' in sys.argv:unpack_settings()
    else:main()
