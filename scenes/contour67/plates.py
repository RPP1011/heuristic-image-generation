"""Render the complete common-class drawing inventory. No evaluator dependencies."""
from pathlib import Path
from plan import save,sha
from contour import Contour,prior
from gesture import prop_layer
from stage import layer
from stream import encode
import numpy as np

def plates():
    e=Contour()
    rows={}
    for name,views in sorted(e.lib.db.items()):
        for v in views:
            for k,s in v['samples'].items():
                if k not in prior().records:continue
                assert k not in rows
                a=prior().records[k]
                assert name==a['kind']
                row=rows[k]=dict(kind=name,quality=e.catalog['quality'][k],score=a['score'])
                p=dict(donors=[int(k)]*2,reflect=False,turn=0,mirror=False,unwarped=True,light=1.,
                       grain=1.,ink=1.,grain_seed=6729,x=.5,y=.5,extent=.64,source_ratios=[s['ratio']]*2)
                im,m,x,y=prop_layer(e.lib,p)
                for style in ('ink','mask'):
                    background=np.full((1024,1024,3),220,np.uint8)
                    layer(background,im if style=='ink' else np.full_like(im,35),m,x,y)
                    data=encode(background)
                    row[style]=sha(data)
                    Path('plates',k+'-'+style+'.png').write_bytes(data)
        if len(rows)%200<20:print(name,len(rows),flush=True)
    assert len(rows)==len(prior().records)
    save('plates',rows)
    print('PLATES',len(rows))
if __name__=='__main__':
    Path('plates').mkdir(exist_ok=True)
    plates()
