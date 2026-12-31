"""Portable scenes for replay and the appearance editor."""
from draw import bundle,render,encode,sha
from plan import read
from trial import draw
from pathlib import Path
import json,zipfile
FILES=["draw.py","paint.py","arrange.py","plan.py","back.py","parse.py","neighbors.py","fit.py","complete.py","surface.py","scope.py","pigments.py","pigments.json","photos.py","extract.py","choose.py"]
def examples():
    for g,idx in [('confirm',range(0,72,9)),('focus',range(0,64,16)),('fresh',range(0,96,24))]:
        h=read(g+'_hashes')
        rows=read(g+'_pigment')
        for i in idx:
            k=f'{i:02d}-0'
            p=rows[k]
            p.pop('ms');p.pop('rss')
            p=bundle(p)
            p.update(group=g,key=k,expected={m:r[k][0] for m,r in h.items() if m not in ('infill','reference')})
            assert sha(encode(render(p)))==p['sha']==p['expected']['pigment']
            yield f'{g}-{i:02d}',p
if __name__=='__main__':
    dest=Path('examples');dest.mkdir(exist_ok=True)
    with zipfile.ZipFile('kit.zip','w') as z:
        def add(k,b):z.writestr(zipfile.ZipInfo(k),b,compress_type=zipfile.ZIP_DEFLATED)
        for f in FILES:add(f,Path(f).read_bytes())
        for name,p in examples():
            b=json.dumps(p,separators=(',',':')).encode()
            (dest/(name+'.json')).write_bytes(b)
            add(name+'.json',b)
        add('README.txt',b"""Pigment / replay
Python 3.10
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay confirm-00.json --out scene.png
python draw.py --replay confirm-00.json --method neutral --out original.png
python draw.py --replay confirm-00.json --layer 0 --place .68 .62 .57 --front --out change.png
python draw.py --replay confirm-00.json --layer 0 --material wooden --tone blue --out paint.png
New prompts require the full repository. Retain program credits with adaptations.
""")
    print('PACKED')
