"""Exploratory extension. Keep a primary interaction together in a crowded plan."""
import numpy as np,re
from plan import read
from gesture import Gesture,bounds,prop_layer,fit_contact

class Bundle(Gesture):
    def __init__(self):
        super().__init__('reach')
        self.ratios=read('axis')
    def plan(self,text,seed):
        p=super().plan(text,seed);p['arm']='bundle'
        layers=p['layers']
        actors=[q for q in layers if 'figure' in q]
        if len(actors)!=1 or re.search(r'\b(beside|next to|left of|right of|alongside)\b',text.lower()):return p
        r=actors[0]['figure']
        h=r['constraint']
        if not h:return p
        idx=next(i for i,q in enumerate(layers) if q['kind']==h['kind'])
        item=layers[idx]
        if 'partner' not in r:
            rest=[q for j,q in enumerate(layers) if j!=idx and q is not actors[0]]
            if not rest:return p
            xy=np.array(r['xy'])
            xy=(xy-xy[7:9].mean(0))/r['scale']
            lo,hi=bounds(xy)
            x,y,d=h['relative'];d=np.clip(d,.42,4.5)
            lo=np.minimum(lo,[x-d/2,y-d/2]);hi=np.maximum(hi,[x+d/2,y+d/2])
            unit_px=min(660/(hi[0]-lo[0]),865/(hi[1]-lo[1]))
            origin=np.array([369.,524.])-(lo+hi)*.5*unit_px
            item.update(x=round(float((origin[0]+unit_px*x)/1024),6),y=round(float((origin[1]+unit_px*y)/1024),6),
                        extent=round(float(d*unit_px/1024),6))
            r.update(scale=round(float(unit_px),5),xy=(origin+xy*unit_px).round(5).tolist(),partner=idx,grouped=True)
            for k,q in enumerate(rest):
                q.update(x=.84,y=round(.52+(.78/len(rest))*(k+.5-len(rest)/2),6),extent=min(.252,.76/len(rest)))
        ratio=self.ratios.get(str(r['images'][0]),{}).get(item['kind'],1.)
        _,mask,_,_=prop_layer(self.lib,item)
        yy,xx=np.where(mask>.5)
        observed=(np.ptp(xx)+1)/(np.ptp(yy)+1)
        if (ratio>1.6 and observed<.625) or (ratio<.625 and observed>1.6):
            item['quarter']=True
            r['quarter']=True
        if r.get('quarter') or r.get('grouped'):
            if 'ik' in r:r['xy']=r.pop('ik')['rest']
            fit_contact(self.lib,r,item,1.)
        return p