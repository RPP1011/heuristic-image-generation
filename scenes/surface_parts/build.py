"""Build a standalone offline studio from the frozen vector and surface models."""
import argparse
import gzip
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pack',action='store_true',help='replace bundled model with textures.json')
    parser.add_argument('--local',action='store_true',help='use local model JSON files')
    parser.add_argument('--extract',action='store_true',help='also write parts.json and textures.json')
    args=parser.parse_args()
    flat=Path('engine.js').exists()
    vec=Path('.') if flat else Path('../vector')
    phrases=Path('phrases.json' if flat else '../phrases.json')
    if args.pack:
        data=gzip.compress(Path('textures.json').read_bytes(),compresslevel=9,mtime=0)
        Path('model').mkdir(exist_ok=True)
        for k in range(6):
            Path(f'model/part{k}.chunk').write_bytes(data[len(data)*k//6:len(data)*(k+1)//6])
    if args.local:
        texture=Path('textures.json').read_text()
        vectors=json.loads(Path('parts.json').read_text()),json.loads(Path('credits.json').read_text())
    else:
        texture=gzip.decompress(b''.join(Path(f'model/part{k}.chunk').read_bytes() for k in range(6))).decode()
        vectors=json.loads(gzip.decompress(b''.join((vec/f'model/part{k}.chunk').read_bytes() for k in range(2))))
    assert set(json.loads(texture)['fields'])==set(vectors[1])
    if args.extract:
        Path('textures.json').write_text(texture)
        Path('parts.json').write_text(json.dumps(vectors[0],separators=(',',':')))
    def js(v):
        return json.dumps(v,separators=(',',':')).replace('<',r'\u003c')
    template=(vec/'studio.html.in').read_text()
    html=template.replace('Vector studio','Surface studio').replace('vector traces','fragments')
    html=html.replace('<!--SURFACE-->',Path('control.html.in').read_text())
    html=html.replace('/*ENGINE*/',(vec/'engine.js').read_text()).replace('/*GROUND*/',(vec/'ground.js').read_text())
    html=html.replace('/*PHRASES*/',js(json.loads(phrases.read_text())['phrases']))
    html=html.replace('/*PLUGIN*/',Path('surface.js').read_text()+'\n'+Path('plugin.js').read_text())
    html=html.replace('/*DATA*/',js(vectors)).replace('/*TEXTURES*/',texture.replace('<',r'\u003c'))
    Path('surface_studio.html').write_text(html)


if __name__=='__main__':
    main()
