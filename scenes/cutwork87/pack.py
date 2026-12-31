"""Portable scenes for replay and the offline editor."""
from draw import bundle,render,encode,sha
from plan import read
from trial import draw
from pathlib import Path
import json,zipfile
FILES=["draw.py","paint.py","arrange.py","plan.py","back.py","parse.py","neighbors.py","fit.py"]
EXAMPLES=[('focus',0),('focus',4),('focus',16),('focus',22),('focus',26),('focus',30),('natural',16),('natural',30),('fresh',0),('fresh',48)]
def examples():
    for group,i in EXAMPLES:
        k=f'{i:02d}-0'
        p=read(group+'_cutwork')[k]
        p.pop('ms');p.pop('rss')
        p=bundle(p)
        assert sha(encode(render(p)))==p['sha']==read(group+'_hashes')['cutwork'][k][0]
        yield group+f'-{i:02d}',p
    for title,text,seed in [('rider','A woman riding a horse on a country path.',2313),('cyclist','A man riding a bicycle through a forest.',2315)]:
        p=bundle(draw(text,seed,'cutwork'))
        p['sha']=sha(encode(render(p)))
        yield title,p
if __name__=='__main__':
    dest=Path('examples');dest.mkdir(exist_ok=True)
    with zipfile.ZipFile('kit.zip','w') as z:
        def add(k,b):z.writestr(zipfile.ZipInfo(k),b,compress_type=zipfile.ZIP_DEFLATED)
        for f in FILES:add(f,Path(f).read_bytes())
        for name,p in examples():
            b=json.dumps(p,separators=(',',':')).encode()
            (dest/(name+'.json')).write_bytes(b)
            add(name+'.json',b)
        add('README.txt',b"""Cutwork / replay
Python 3.10
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay rider.json --out scene.png
python draw.py --replay rider.json --method separate --out separate.png
python draw.py --replay focus-00.json --layer 0 --place .68 .62 .57 --front --out change.png
python draw.py --replay rider.json --edit rider-edit.json --out edited.png
Save an edit from the matching example in the studio before running the last command.
New prompts require the full repository. Retain program credits with adaptations.
""")
    print('PACKED')
