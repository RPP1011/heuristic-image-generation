"""Trace canonical surfaces and aligned details to both training sources before staging."""
from alloy import *
from plan import read,save
from parts import artwork
from pathlib import Path
import sys

def descriptor(x):
    v=cv.resize(gray(x),(24,24),interpolation=cv.INTER_AREA).ravel()
    v-=v.mean()
    return v/max(.0001,np.linalg.norm(v))
def band(x):
    v=gray(x)
    return v-blur(v,1.4)
def corr(a,b):
    a=a-a.mean();b=b-b.mean()
    return float(a@b/max(.0001,np.linalg.norm(a)*np.linalg.norm(b)))
def measure():
    model=Alloy('joint')
    lib=model.lib
    ids=sorted({int(i) for views in lib.db.values() for v in views for i in v['samples']})
    matrix=np.stack([descriptor(extend(raw(lib,i),paths(lib.get(i)['outline'])>0)) for i in ids])
    dictionary=np.vstack([matrix,matrix.reshape(-1,24,24)[:,:,::-1].reshape(len(ids),-1)])
    out={}
    for g in ['natural','fresh']:
        plans=read(g+'_joint')
        for v in read('natural' if g=='natural' else 'holdout'):
            for j,seed in enumerate(v['seeds']):
                k=f"{v['index']:02d}-{j}"
                p=model.plan(v['text'],seed)
                for i,q in enumerate(p['layers']):
                    if 'figure' in q:continue
                    assert q['donors']==plans[k]['layers'][i]['donors']
                    a,b=q['donors']
                    z,m,x,y,w=material(lib,q)
                    f=q['fusion']['share']
                    rec=out[g+'/'+k+'/'+str(i)]=dict(donors=[a,b],kind=q['kind'],area=round(float(w[m].mean()),5),scores={})
                    valid=cv.erode(m.astype('uint8'),np.ones((5,5),'uint8'))>0
                    if valid.sum()<64:valid=m
                    images=dict(first=x,solo=y,mean=f*x+(1-f)*y,alloy=z)
                    sims=dictionary@np.stack([descriptor(extend(np.clip(pic,0,255),m)) for pic in images.values()]).T
                    for col,(name,pic) in enumerate(images.items()):
                        pic=np.clip(pic,0,255)
                        d=np.maximum(sims[:len(ids),col],sims[len(ids):,col])
                        main=int(d.argmax())
                        hf=band(pic)[valid]
                        row=rec['scores'][name]=dict(nearest=ids[main],similarity=round(float(d[main]),5))
                        row['corr']=[round(corr(band(h)[valid],hf),5) for h in (x,y)]
                        row['rmse']=[round(float(np.mean((pic[valid]-h[valid])**2)**.5),4) for h in (x,y)]
                        row['rank']=[1+int((d>d[ids.index(t)]).sum()) for t in (a,b)]
        print(g,len(out),flush=True)
    save('reuse_rows',out)

def report():
    rows=list(read('reuse_rows').values())
    summary={}
    def med(x):return round(float(np.median(x)),5)
    for name in rows[0]['scores']:
        v=[q['scores'][name] for q in rows]
        summary[name]=dict(first=sum(r['nearest']==q['donors'][0] for r,q in zip(v,rows)),
            second=sum(r['nearest']==q['donors'][1] for r,q in zip(v,rows)),
            either=sum(r['nearest'] in q['donors'] for r,q in zip(v,rows)),
            top5=sum(min(r['rank'])<=5 for r in v),
            closer_corr=med([max(q['corr']) for q in v]),other_corr=med([min(q['corr']) for q in v]),
            near_error=med([min(q['rmse']) for q in v]),similarity=med([q['similarity'] for q in v]))
    save('reuse',dict(n=len(rows),distinct=len({k for v in rows for k in v['donors']}),
        distinct_pairs=len({tuple(sorted(v['donors'])) for v in rows}),
        area=np.percentile([r['area'] for r in rows],[5,50,95]).round(4).tolist(),methods=summary))
    print(summary)
if __name__=='__main__':
    if '--report' not in sys.argv:measure()
    report()
