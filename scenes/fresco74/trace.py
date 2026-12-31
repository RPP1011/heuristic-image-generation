"""Can a logged object be traced to a source from final pixels and approximate pose alone?"""
from alloy import Alloy,raw,paths,extend,cv,np,gray
from fresco import METHODS
from plan import read,save,sha
from pathlib import Path
import sys

def feature(x):
    v=cv.resize(x,(24,24),interpolation=cv.INTER_AREA).astype('f').ravel()
    v-=v.mean()
    return v/max(.0001,np.linalg.norm(v))

def footprint(q,actors):
    # Work in canvas coordinates. Take an unmasked rectangular crop, retaining
    # background and occluders. Dictionary entries include both reflections.
    r=np.clip(q['ratio'],.09,11.)
    size=q['extent']*1024
    w,h=max(10,int(size*min(1,r))),max(10,int(size*min(1,1/r)))
    y,x=(np.indices((144,144),dtype='f')+.5)/144-.5
    dx,dy=x*w,y*h
    theta=np.deg2rad(q['turn'])
    a,b=np.cos(theta),np.sin(theta)
    u,v=a*dx+b*dy,-b*dx+a*dy
    if actors and q.get('quarter'):u,v=-v,u
    return (u+1024*q['x']).astype('f'),(v+1024*q['y']).astype('f')

def measure():
    lib=Alloy().lib
    ids=sorted({int(i) for views in lib.db.values() for v in views for i in v['samples']})
    matrix=np.stack([feature(gray(extend(raw(lib,i),paths(lib.get(i)['outline'])>0))) for i in ids])
    bank=np.vstack([matrix,matrix.reshape(-1,24,24)[:,:,::-1].reshape(len(ids),-1)])
    out={}
    for g in ['natural','fresh']:
        plans=read(g+'_joint')
        logs={m:read(g+'_'+m) for m in METHODS}
        for k,r in sorted(plans.items()):
            queries=[]
            for i,q in enumerate(r['layers']):
                if 'figure' in q:continue
                uv=footprint(q,any('figure' in t for t in r['layers']))
                rec=out[g+'/'+k+'/'+str(i)]=dict(donors=q['donors'],kind=q['kind'],scores={})
                queries.append((rec,uv))
            if not queries:continue
            for m in METHODS:
                data=Path(g,m,k+'.png').read_bytes()
                assert sha(data)==logs[m][k]['sha']
                img=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_GRAYSCALE)
                for rec,(u,v) in queries:
                    pic=cv.remap(img,u,v,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
                    sims=bank@feature(pic)
                    score=np.maximum(*np.split(sims,2))
                    donor=max(score[ids.index(t)] for t in rec['donors'])
                    rec['scores'][m]=dict(nearest=ids[int(score.argmax())],best=round(float(score.max()),5),
                        rank=1+int((score>donor).sum()),similarity=round(float(donor),5))
        print(g,len(out),len(ids),flush=True)
    save('trace_rows',out)

def report():
    rows=list(read('trace_rows').values())
    out=dict(n=len(rows),donors=len({d for q in rows for d in q['donors']}),methods={})
    for m in METHODS:
        v=[r['scores'][m] for r in rows]
        out['methods'][m]=dict(top1=sum(q['nearest'] in r['donors'] for q,r in zip(v,rows)),
            top5=sum(q['rank']<=5 for q in v),median_similarity=round(float(np.median([q['similarity'] for q in v])),5))
    print(out)
    save('trace',out)
if __name__=='__main__':
    if '--report' not in sys.argv:measure()
    report()
