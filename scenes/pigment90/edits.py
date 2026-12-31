"""Render the complete grid of two independent, layer-local material choices."""
from draw import render,encode,sha,palette
from plan import read,save
from pathlib import Path
import numpy as np,cv2 as cv,base64
OPTIONS=['original','red','green','yellow','blue','purple','wooden','metallic']
def edit(p,choices):
    spec=dict(source=p['sha'],layers=[])
    for l,w in zip(p['layers'],choices):
        op=l['surface']
        for k in ('hue','material'):op.pop(k,None)
        field='material' if w in ('wooden','metallic') else 'hue'
        layer=dict(hue='original',material='original',relief=False)
        if w!='original':
            op[field]=dict(name=w,**palette()[w]);layer[field]=w
        spec['layers'].append(layer)
    return spec
def build(i):
    name=f'confirm-{i:02d}'
    p=read('examples/'+name)
    assert len(p['layers'])==2
    original=[l['surface']['hue']['name'] for l in p['layers']]
    rows=[]
    for a in OPTIONS:
        for b in OPTIONS:
            spec=edit(p,[a,b])
            pic=render(p)
            digest=sha(encode(pic))
            if [a,b]==original:assert digest==p['sha']
            if i==0 and [a,b]==['metallic','blue']:save('test-edit',dict(**spec,expected=digest))
            thumb=cv.resize(pic,(216,216),interpolation=cv.INTER_AREA)
            bb=cv.imencode('.webp',thumb,[cv.IMWRITE_WEBP_QUALITY,64])[1].tobytes()
            rows.append(dict(sha=digest,src=base64.b64encode(bb).decode()))
    save('grid/'+name,dict(name=name,text=p['text'],original=original,sha=p['sha'],options=OPTIONS,rows=rows,
        subjects=[s['kind'] for s in p['layers']],credits=p['credits']))
    print(name,'GRID',flush=True)
if __name__=='__main__':
    from multiprocessing import Pool
    Path('grid').mkdir(exist_ok=True)
    with Pool(3) as pool:pool.map(build,range(0,72,9))
    print('EDITED')
