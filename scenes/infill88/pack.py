"""Portable scenes for replay and six-way comparisons."""
from draw import bundle,render,encode,sha
from plan import read
from trial import draw
from pathlib import Path
import json,zipfile
FILES=["draw.py","paint.py","arrange.py","plan.py","back.py","parse.py","neighbors.py","fit.py","complete.py"]
def examples():
    import numpy as np
    idx=0
    for g,n in [('fresh',4),('natural',2),('focus',2)]:
        h=read(g+'_hashes')
        rows=read(g+'_weave')
        keys=[k for k in sorted(rows) if h['infill'][k]!=h['cutwork'][k]]
        keys.sort(key=lambda k:sum(l.get('added',0) for l in rows[k]['layers']))
        for j in np.linspace(0,len(keys)-1,n,dtype=int):
            k=keys[j]
            p=rows[k]
            p.pop('ms');p.pop('rss')
            p=bundle(p)
            p.update(group=g,key=k,expected={m:r[k][0] for m,r in h.items() if m!='reference'},method='infill')
            p['sha']=sha(encode(render(p)))
            assert p['sha']==p['expected']['infill']
            yield f'case-{idx:02d}',p
            idx+=1
if __name__=='__main__':
    dest=Path('examples');dest.mkdir(exist_ok=True)
    with zipfile.ZipFile('kit.zip','w') as z:
        def add(k,b):z.writestr(zipfile.ZipInfo(k),b,compress_type=zipfile.ZIP_DEFLATED)
        for f in FILES:add(f,Path(f).read_bytes())
        for name,p in examples():
            b=json.dumps(p,separators=(',',':')).encode()
            (dest/(name+'.json')).write_bytes(b)
            add(name+'.json',b)
        add('README.txt',b"""Infill / replay
Python 3.10
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay case-00.json --out scene.png
python draw.py --replay case-00.json --method cutwork --out original.png
python draw.py --replay case-00.json --layer 0 --place .68 .62 .57 --front --out change.png
New prompts require the full repository. Retain program credits with adaptations.
""")
    print('PACKED')
