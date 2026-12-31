"""Counterfactual removals at original coordinates and scale. No new rank or resize."""
from contour import Contour,METHODS
from stream import encode,masks,form
from stage import layer
from gesture import prop_layer
from plan import read,save,sha
from pathlib import Path
import numpy as np

def isolate(method):
    e=Contour(method)
    decisions=read('natural_'+method)
    rows={}
    for i,item in enumerate(read('natural')):
        for j,seed in enumerate(item['seeds']):
            k=f'{i:02d}-{j}'
            p=e.plan(item['text'],seed)
            for name in item['pair']:
                if name=='person':continue
                found=[(u,l) for u,l in enumerate(p['layers']) if l['kind']==name and 'figure' not in l]
                if len(found)!=1:continue
                u,q=found[0]
                b=decisions[k]['layers'][u]
                for key in ['x','y','extent','donors','tone','kind']:assert q[key]==b[key]
                bg=np.full((1024,1024,3),220,np.uint8)
                layer(bg,*prop_layer(e.lib,q))
                data=encode(bg)
                digest=sha(data)
                path=Path('isolated',digest+'.png')
                if not path.exists():path.write_bytes(data)
                _,src=masks(e.lib,q)
                _,out,_=form(e.lib,q,'space')
                iou=(out&src).sum()/(out|src).sum()
                rows[k+'/'+name]=dict(sha=digest,layer=u,donor=q['donors'][1],
                    iou=round(float(iou),5),extent=q['extent'])
    return rows

if __name__=='__main__':
    Path('isolated').mkdir(exist_ok=True)
    allrows={m:isolate(m) for m in METHODS}
    assert all(r.keys()==allrows['vista'].keys() for r in allrows.values())
    save('isolated',allrows)
    print('ISOLATED',len(allrows['vista']),len(list(Path('isolated').glob('*.png'))))
