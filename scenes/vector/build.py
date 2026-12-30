"""Build a standalone studio with the bundled model, or pack a new fit."""
from pathlib import Path
import gzip
import json
import argparse


def bundle():
    bank,credits = [json.loads(Path(n+'.json').read_text()) for n in ('parts','credits')]
    ids = [str(p['id']) for group in bank.values() for f in group for p in f['parts']]
    assert len(bank)==80 and len(ids)==len(set(ids))==640 and set(ids)==credits.keys()
    assert all(c['license'] in (4,5) and c['url'].startswith('https://www.flickr.com/')
               for c in credits.values())
    return json.dumps([bank,credits],separators=(',',':')).replace('<',r'\u003c')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pack',action='store_true',help='replace bundled checkpoint with local fit')
    parser.add_argument('--local',action='store_true',help='build using a local fit')
    parser.add_argument('--extract',action='store_true',help='also extract weights for render.py')
    args=parser.parse_args()
    if args.local or args.pack:
        data=bundle()
        if args.pack:
            compressed=gzip.compress(data.encode(),compresslevel=9,mtime=0)
            Path('model').mkdir(exist_ok=True)
            for j in range(2):
                Path(f'model/part{j}.chunk').write_bytes(compressed[len(compressed)*j//2:len(compressed)*(j+1)//2])
    else:
        data=gzip.decompress(b''.join(Path(f'model/part{j}.chunk').read_bytes() for j in range(2))).decode()
    if args.extract:
        for name,records in zip(('parts','credits'),json.loads(data)):
            Path(name+'.json').write_text(json.dumps(records,separators=(',',':')))
    html = Path('studio.html.in').read_text().replace('/*ENGINE*/',Path('engine.js').read_text()).replace('/*DATA*/',data)
    path=Path('../phrases.json')
    phrases=json.loads((path if path.exists() else Path('phrases.json')).read_text())['phrases']
    html=html.replace('/*GROUND*/',Path('ground.js').read_text())
    html=html.replace('/*PHRASES*/',json.dumps(phrases,separators=(',',':')).replace('<',r'\u003c'))
    Path('vector_studio.html').write_text(html)


if __name__=='__main__':
    main()
