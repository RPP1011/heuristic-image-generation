"""Held-out silhouette recovery given the same 13 keypoints for every method."""
import numpy as np,cv2 as cv,json,sys
from bodyfit import read as annotated,N
from tailor import shape,library
from actor import figure
from plan import save,read

def run():
    db=library()
    seen=set(r['image'] for g in ['natural','holdout'] for r in read(g) if 'image' in r)
    training=set(map(int,db.ids))
    rows=[]
    for image,ann,xy,target in annotated('val'):
        if image in seen:continue
        assert image not in training
        seen.add(image)
        u=float(np.linalg.norm(xy[1:3].mean(0)-xy[7:9].mean(0)))
        r=dict(xy=xy.tolist(),scale=u,face=1 if xy[0,0]>=xy[1:3,0].mean() else -1,
            palette=dict(shirt='dddddd',pants='cccccc',hair='666666',skin='999999',shoe='bbbbbb',long=False,band=False))
        img=np.zeros((N,N,3),'uint8')
        figure(img,r)
        masks={'context':img.max(2)>0}
        r['patterns']=db.retrieve(xy,[])
        for m in ['rig','nearest','blend']:
            sdf,*_,center,extent=shape(xy,r,m,n=144)
            sc=extent/144
            affine=np.array([[sc,0,center[0]-extent*.5],[0,sc,center[1]-extent*.5]])
            masks[m]=cv.warpAffine(sdf,affine,(N,N),borderValue=-20)>0
        scores={m:round(float((v&target).sum()/(v|target).sum()),6) for m,v in masks.items()}
        rows.append(dict(image=image,annotation=ann,iou=scores,neighbors=[q['annotation'] for q in r['patterns']]))
    save('hold_rows',rows)
def report():
    rows=read('hold_rows')
    x={m:np.array([r['iou'][m] for r in rows]) for m in rows[0]['iou']}
    rng=np.random.default_rng(80943);ix=rng.integers(0,len(rows),size=(10000,len(rows)))
    out=dict(n=len(rows),iou={m:round(float(v.mean()),6) for m,v in x.items()})
    for m in ('context','rig','nearest'):
        d=x['blend']-x[m]
        out['blend_minus_'+m]=np.round([d.mean(),*np.percentile(d[ix].mean(1),[2.5,97.5])],6).tolist()
    print(out);save('hold',out)
if __name__=='__main__':
    if '--report' not in sys.argv:run()
    report()
