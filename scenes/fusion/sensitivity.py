"""Post hoc sensitivity check. Vary channel dominance, mass and distance together."""
from pathlib import Path
from build import packed
from prompts import manifest
import json,sys,hashlib
import numpy as np
from PIL import Image

def measure():
    ps=manifest()
    with packed('archive') as f:
        hashes={k:h for h,k in (line.decode().split() for line in f.extractfile('hashes.txt'))}
        scores=json.load(f.extractfile('scores.json'))
    records=[]
    for r in scores:
        idx=int(r['key'][:-2])
        if idx>=48:continue
        p=ps[idx]
        name=r['method']+'/'+r['key']+'.png'
        path=Path('out',name)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[name]
        with Image.open(path) as im:
            a=np.asarray(im.convert('RGB'),np.float32)/255
        red,green,blue=a.transpose(2,0,1)
        channels=[red-np.maximum(green,blue),blue-np.maximum(green,red)]
        if p['color']=='blue':channels.reverse()
        tests={}
        for setting,t,m,d in [('loose',.05,.0005,.06),('original',.15,.0015,.12),('tight',.25,.003,.18)]:
            w=[np.maximum(0,c-t) for c in channels]
            centers=[float(x.sum(axis=p['axis'])@np.linspace(0,1,1024)/max(1.,float(x.sum()))) for x in w]
            valid=bool(min(x.mean() for x in w)>=m)
            passed=bool(valid and (centers[0]-centers[1])*p['sign']>d)
            tests[setting]=[valid,passed,passed and r['assignment'],passed and r['exact']]
        assert tests['original']==[r['both'],r['color_pass'],r['joint'],r['strict']]
        records.append(dict(method=r['method'],key=r['key'],tests=tests))
    assert len(records)==576
    Path('sensitivity.json').write_text(json.dumps(records,separators=(',',':'))+'\n')
def report():
    rows=json.loads(Path('sensitivity.json').read_text())
    for m in ['compose','mask','mean','natural','fusion','reference']:
        ordered=sorted([r for r in rows if r['method']==m],key=lambda r:r['key'])
        for t in ['loose','original','tight']:
            a=np.array([r['tests'][t] for r in ordered]).reshape(24,2,2,4)
            print(m,t,'individual',a.sum((0,1,2)),'reversed',a.all(1).sum((0,1)))
if __name__=='__main__':
    if '--measure' in sys.argv:measure()
    report()
