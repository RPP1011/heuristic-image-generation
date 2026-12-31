"""Measure projected masks and occlusion independently of any image encoder."""
from scope import Scope
from stream import paint_flow
from plan import read,save
import numpy as np,cv2 as cv

def project(lib,q):
    _,m=paint_flow(lib,q,'guided')
    h,w=m.shape
    left=round(q['x']*1024-w/2)
    top=round(q['y']*1024-h/2)
    mask=np.zeros((1024,1024),'uint8')
    x=max(left,0);y=max(top,0);x1=min(1024,left+w);y1=min(1024,top+h)
    mask[y:y1,x:x1]=m[y-top:y1-top,x-left:x1-left]>.5
    return mask

def main():
    prompts=read('contrast')
    data={}
    for m in ['bound','link']:
        engine=Scope(m)
        for i,row in enumerate(prompts):
            for j,seed in enumerate(row['seeds']):
                p=engine.plan(row['text'],seed)
                a,b=[project(engine.lib,q) for q in p['layers']]
                back=p.get('operator',{}).get('order',[0,1])[0]
                n=int((a&b).sum())
                sep=0. if n else float(cv.distanceTransform(1-a,cv.DIST_L2,5)[b>0].min())
                data[m+f'/{i:02d}-{j}']=dict(gap=round(sep,2),hidden=round(n/int((a,b)[back].sum()),6),
                    first_left=bool(np.where(a)[1].mean()<np.where(b)[1].mean()))
    save('contact',data)
    for m in ('bound','link'):
        for group in ('direction','action','support'):
            vals=[v for k,v in data.items() if k.startswith(m+'/') and prompts[int(k[-4:-2])]['group']==group]
            print(m,group,len(vals),sum(v['gap']<=4 for v in vals),sum(v['hidden']>.5 for v in vals))
    print('CONTACT')
if __name__=='__main__':main()