"""Pack generation, traces and previews into one offline HTML file."""
import base64
import io
import json
from pathlib import Path
import tarfile
import sys
sys.path.append("../relations")
from unpack import model

def main():
    if Path('results.tgz').exists():
        ar=tarfile.open('results.tgz')
        read=lambda k:ar.extractfile(k).read()
        preview=tarfile.open(fileobj=io.BytesIO(b''.join(p.read_bytes() for p in sorted(Path('previews').glob('*.chunk')))))
        panel=lambda k:preview.extractfile(k).read()
    else:
        read=panel=lambda k:Path(k).read_bytes()
    (parts,credits),tex=model()
    scores=json.loads(read('scores.json'))
    traces=[json.loads(line) for line in read('traces.jsonl').splitlines()]
    prompt=json.loads(Path('prompts.json').read_text())
    sheets={r['key']:base64.b64encode(panel('sheets/'+r['key']+'.webp')).decode()
            for r in scores if r['method']=='reference'}
    assert len(sheets)==112
    payload=dict(parts=parts,credits=credits,texture=json.loads(tex),geometry=json.loads(Path('../relations/model.json').read_text()),
                 scores=scores,prompts=prompt,sheets=sheets,traces=traces,atlas=json.loads(Path('atlas.json').read_text()),contacts=json.loads(read('contacts.json')))
    source=[]
    for name in ('engine.js','surface.js','planner.js','compose.js','control.js','figure.js'):
        f=Path(name)
        if not f.exists():f=Path('../vector' if name=='engine.js' else '../surface_parts' if name=='surface.js' else '../relations')/name
        source.append(f.read_text())
    template=Path('studio.html.in').read_text().replace('/*LIB*/','\n'.join(source))
    data=json.dumps(payload,separators=(',',':')).replace('<',r'\u003c')
    Path('pose_studio.html').write_text(template.replace('/*DATA*/',data))


if __name__=='__main__':
    main()
