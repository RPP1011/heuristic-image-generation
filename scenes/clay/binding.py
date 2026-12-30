"""Paired pixel test on every swap with a clear vertical order.

Positive response = the first image became redder / less blue at the top
and the second image did so lower down. No object detector or compositing
trace is used. A scene change between prompts could fool this diagnostic.
"""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image
from prompts import manifest
from build import packed

def main():
    data=manifest()
    with packed('archive') as a:
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
    def redness(key):
        path=Path('out')/key
        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[key]
        with Image.open(path) as im:
            assert im.size==(1024,1024)
            rgb=np.asarray(im.convert('RGB'),np.int16)
        return rgb[:,:,0]-rgb[:,:,2]
    def centroid(delta):
        # Suppress weak changes. Require at least 0.1% of the image.
        mask=delta>48
        weights=mask.sum(1)
        return dict(pixels=int(weights.sum()),y=float(weights@np.arange(1024)/max(1,weights.sum())))
    results={}
    for method in ['contact','hollow','structure','light','clay','reference']:
        rows=[]
        for i in range(48,72,2):
            first,second=data[i]['roles']
            if first!='ears' and second!='wheels':continue
            assert data[i]['colors']==['red','blue'] and data[i+1]['colors']==['blue','red']
            for seed in (0,1):
                diff=redness(f'{method}/{i}-{seed}.png')-redness(f'{method}/{i+1}-{seed}.png')
                top,bottom=centroid(diff),centroid(-diff)
                active=min(top['pixels'],bottom['pixels'])>=1049
                delta=bottom['y']-top['y']
                rows.append(dict(index=i,seed=seed,top=top,bottom=bottom,active=active,
                                 delta_y=delta,passed=active and delta>51.2))
        assert len(rows)==16
        results[method]=dict(active=sum(r['active'] for r in rows),passed=sum(r['passed'] for r in rows),
                             n=len(rows),rows=rows)
        print(method,results[method]['active'],results[method]['passed'])
    Path('binding.json').write_text(json.dumps(results,indent=1)+'\n')
if __name__=='__main__':main()
