"""Remove only the chosen Contour layer, including its shadow, preserving other placements."""
from plan import read,save,sha
from contour import Contour
from gesture import prop_layer
from stream import encode
from pathlib import Path
import numpy as np
e=Contour()
out={}
ps=read('natural')
rows=read('isolated')['contour']
folder=Path('removed');folder.mkdir(exist_ok=True)
for key,row in sorted(rows.items()):
    k,name=key.split('/')
    case=ps[int(k[:2])]
    p=e.plan(case['text'],case['seeds'][int(k[-1])])
    u=row['layer']
    q=p['layers'][u]
    assert q['kind']==name and q['donors'][1]==row['donor']
    _,mask,x,y=prop_layer(e.lib,q)
    iy,ix=np.where(mask>.5)
    box=[max(0,int(x+ix.min())),max(0,int(y+iy.min())),min(1024,int(x+ix.max())+1),min(1024,int(y+iy.max())+1)]
    order=range(len(p['layers']))
    op=p.pop('operator',{})
    if not any('figure' in v for v in p['layers']):order=op.get('order') or order
    p['layers']=[p['layers'][i] for i in order if i!=u]
    b=encode(e.render(p))
    h=sha(b)
    (folder/(h+'.png')).write_bytes(b)
    out[key]=dict(sha=h,box=box)
save('removed',{'contour':out})
print('REMOVED',len(out))
