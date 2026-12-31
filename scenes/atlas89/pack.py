"""Portable scenes for replay and patch exchange."""
from draw import bundle,render,encode,sha
from plan import read
from trial import draw
from pathlib import Path
import json,zipfile
FILES=["draw.py","paint.py","arrange.py","plan.py","back.py","parse.py","neighbors.py","fit.py","complete.py","learn.py","photos.py","atlas.py","extract.py"]
def examples():
    for g,idx in [('fresh',[0,16,32,48,64,80]),('focus',[0,8,16,24]),('natural',[16,24])]:
        h=read(g+'_hashes')
        for m in (['atlas','hybrid'] if g=='natural' else ['atlas']):
            rows=read(g+'_'+m)
            for i in idx:
                k=f'{i:02d}-0'
                p=rows[k]
                p.pop('ms');p.pop('rss')
                p=bundle(p);p.update(group=g,key=k)
                assert sha(encode(render(p)))==p['sha']==h[m][k][0]
                yield f'{g}-{i:02d}-{m}',p
if __name__=='__main__':
    dest=Path('examples');dest.mkdir(exist_ok=True)
    with zipfile.ZipFile('kit.zip','w') as z:
        def add(k,b):z.writestr(zipfile.ZipInfo(k),b,compress_type=zipfile.ZIP_DEFLATED)
        for f in FILES:add(f,Path(f).read_bytes())
        for name,p in examples():
            b=json.dumps(p,separators=(',',':')).encode()
            (dest/(name+'.json')).write_bytes(b)
            add(name+'.json',b)
        add('README.txt',b"""Atlas / replay
Python 3.10
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay fresh-00-atlas.json --out scene.png
python draw.py --replay fresh-00-atlas.json --splice fresh-48-atlas.json --role core --out change.png
python draw.py --replay natural-16-hybrid.json --layer 0 --toggle --out hidden.png
New prompts require the full repository. Retain program credits with adaptations.
""")
    print('PACKED')
