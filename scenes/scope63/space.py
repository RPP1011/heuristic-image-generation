"""Exploratory visibility constraint applied after fitting the relative layout."""
from scope import Scope
from contact import project
from plan import read,save,sha
from stream import encode
from pathlib import Path
from time import perf_counter
import numpy as np,cv2 as cv,resource

def adjust(lib,p):
    op=p.get('operator')
    if op is None:return
    back=op['order'][0]
    separate=op['token']=='beside'
    layers=p['layers']
    masks=[cv.resize(project(lib,l),(256,256),interpolation=cv.INTER_NEAREST) for l in layers]
    centers=np.array([[l['x'],l['y']] for l in layers])
    sizes=np.array([l['extent'] for l in layers])[:,None]
    for j in range(41):
        # Add horizontal clearance in 2.5% increments, refitting both layers together.
        dst=centers+np.array([[-.0125*j,0],[.0125*j,0]])
        lo=(dst-sizes*.5).min(0);hi=(dst+sizes*.5).max(0)
        scale=min(1.,.86/max(hi-lo))
        dest=(dst-(lo+hi)*.5)*scale+[.50,.52] if j else centers
        def transform(i):
            x,y=(dest[i]-scale*centers[i])*256
            return cv.warpAffine(masks[i],np.array([[scale,0,x],[0,scale,y]]),(256,256),flags=cv.INTER_NEAREST)
        m=[transform(i) for i in range(2)]
        hidden=float((m[0]&m[1]).sum()/max(1,m[back].sum()))
        if separate:
            if not np.any(cv.dilate(m[0],np.ones((13,13),'uint8'))&m[1]):break
        elif hidden<=.25:break
    op.update(steps=j,estimate=round(hidden,5))
    if j:
        for i,l in enumerate(layers):
            l.update(x=round(float(dest[i,0]),6),y=round(float(dest[i,1]),6),
                     extent=round(float(sizes[i,0]*scale),6))

class Space(Scope):
    def __init__(self):super().__init__('link')
    def plan(self,text,seed):
        p=super().plan(text,seed)
        adjust(self.lib,p)
        p['policy']='space'
        return p

def main():
    e=Space()
    rows={};hashes={};measurements={}
    d=Path('spacing/focus/space');d.mkdir(parents=True,exist_ok=True)
    links=read('contrast_link')
    for i,q in enumerate(read('contrast')):
        for j,seed in enumerate(q['seeds']):
            k=f'{i:02d}-{j}'
            start=perf_counter()
            p=e.plan(q['text'],seed)
            data=encode(e.render(p))
            (d/(k+'.png')).write_bytes(data)
            ms=round((perf_counter()-start)*1000,3)
            digest=sha(data)
            hashes[k]=[digest,0]
            op=p.get('operator')
            if not op or not op['steps']:assert links[k]['sha']==digest
            a,b=[project(e.lib,l) for l in p['layers']]
            back=op['order'][0] if op else 0
            n=int((a&b).sum())
            sep=0. if n else float(cv.distanceTransform(1-a,cv.DIST_L2,5)[b>0].min())
            rows[k]=dict(sha=digest,seed=seed,ms=ms,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                         gap=round(sep,2),hidden=round(n/int((a,b)[back].sum()),6),
                         operator=op,layers=[{f:l[f] for f in ('kind','x','y','extent','tone','images','donors')} for l in p['layers']])
    save('spacing/focus_hashes',{'space':hashes})
    save('contrast_space',rows)
    print('SPACED')
if __name__=='__main__':main()