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
    Path('glyphs.json').write_bytes(gzip.decompress(b''.join(p.read_bytes() for p in sorted(Path('checkpoint').glob('*.chunk')))))
    Path('parts.json').write_text(json.dumps(parts()))
    with tarfile.open('../settings/model.tgz') as f:
        Path('world.json').write_bytes(f.extractfile('world.json').read())
    with packed('../views/checkpoint') as f:
        for name in ('views','credits'):
            Path(name+'.json').write_bytes(f.extractfile(name+'.json').read())

def main():
    payload=dict(motions=json.loads(Path("../interact/motions.json").read_text()),evidence=json.loads(Path('../grounding/evidence.json').read_text()),parts=parts(),prompts=json.loads(Path('prompts.json').read_text()))
    with tarfile.open('../settings/model.tgz') as f:
        payload['world']=json.load(f.extractfile('world.json'))
    with packed('../views/checkpoint') as f:
        payload['views']=json.load(f.extractfile('views.json'))
        payload['credits']=json.load(f.extractfile('credits.json'))
    payload['glyphs']=json.loads(gzip.decompress(b''.join(p.read_bytes() for p in sorted(Path('checkpoint').glob('*.chunk')))))
    source=payload['views']
    keys=set(payload['glyphs']['programs'])
    assert len(keys)==237
    catalog={k:{'contrast':v['contrast'],'typical':v['contrast']} for k,v in source['catalog'].items()}
    thin={k:{'matches':source['materials'][k]['matches']} for k in sorted(keys)}
    bank={k:source['bank'][k] for k in sorted(keys)}
    assert all('texture' not in s for s in bank.values())
    payload['views']=dict(catalog=catalog,materials=thin,bank=bank)
    for name in ('../relations/model','../articulation/atlas'):
        p=Path(name+'.json')
        payload[p.stem]=json.loads(p.read_text())
    code='\n'.join(Path(k+'.js').read_text() for k in (
        '../vector/engine','../relations/planner','../relations/compose','../articulation/control',
        '../articulation/figure','../settings/environment','../forms/forms','../quilt/quilt','../grounding/ground','../views/views','../interact/interact','glyphs'))
    template=Path('viewer.html.in').read_text().replace('/*LIB*/',code)
    def save(f):
        data=json.dumps(payload,separators=(',',':')).replace('<',r'\u003c')
        Path(f+'.html').write_text(template.replace('/*DATA*/',data))
    save('pattern_studio')
    if '--studio-only' in sys.argv:return
    payload['photo']=True
    payload['views']['materials']={k:source['materials'][k] for k in sorted(keys)}
    with packed('archive') as f:
        payload['detections']=json.load(f.extractfile('detections.json'))
        payload['scores']=json.load(f.extractfile('scores.json'))
        payload['records']=[json.loads(row) for row in f.extractfile('traces.jsonl')]
    with packed('previews') as f:
        payload['strips']={Path(m.name).stem:base64.b64encode(f.extractfile(m).read()).decode() for m in f}
    assert len(payload['strips'])==128 and len(payload['scores'])==768
    with packed('extension') as f:
        payload['extra']={Path(m.name).stem:base64.b64encode(f.extractfile(m).read()).decode() for m in f if m.name.endswith('.webp')}
        payload['scores'].extend(r for r in json.load(f.extractfile('scores.json')) if r['method']=='primary')
        payload['records'].extend(json.loads(r) for r in f.extractfile('traces.jsonl'))
        payload['detections'].update({k:v for k,v in json.load(f.extractfile('detections.json')).items() if k.startswith('primary/')})
    assert len(payload['extra'])==128 and len(payload['scores'])==896
    save('pattern_study')

if __name__=='__main__':
    if '--unpack' in sys.argv:unpack()
    else:main()
