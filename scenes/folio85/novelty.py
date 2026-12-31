"""Check complete output against the entire registered photo bank and measure patch reuse."""
from plan import read,save,sha
from collections import Counter
from pathlib import Path
import sys,numpy as np,cv2 as cv
methods=['ground','stage','cast','region','fitted','folio','reference']
def contrast(z):
    v=cv.cvtColor(z,cv.COLOR_BGR2GRAY).reshape(15,16,15,16).transpose(0,2,1,3).reshape(225,-1)
    return v-v.mean(1,keepdims=True)
def patch(x,y):
    x=contrast(x);y=np.stack([contrast(a) for a in y])
    r=(x*y).sum(2)/np.maximum(.001,np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=2))
    best=r.max(0)[x.std(1)>=5]
    return [len(best),int((best>=.95).sum()),int((best>=.995).sum())]
def run():
    from pigment import synthesize
    from atmosphere import synthesize as prior
    ids=sorted({q['image'] for q in read('sources')+read('extra_sources')})
    def small(x):
        return cv.resize(x,(32,32),interpolation=cv.INTER_AREA).astype('f')/255
    bank=np.stack([small(cv.imread(f'photos/{k}.jpg')) for k in ids])
    scaled=np.stack([bank,bank[:,:,::-1]],1).reshape(2*len(bank),-1)
    sizes=(scaled*scaled).sum(1)
    out=[]
    for g in ('fresh','natural'):
        h=read(g+'_hashes')
        for m in methods:
            logs=read(g+'_'+m) if m in ('stage','folio') else {}
            keys=sorted(h[m])
            shots=[]
            for k in keys:
                b=Path(g,m,k+'.png').read_bytes()
                assert sha(b)==h[m][k][0]
                shots.append(small(cv.imdecode(np.frombuffer(b,np.uint8),1)).ravel())
            x=np.stack(shots)
            d=np.sqrt(np.maximum(0,((x*x).sum(1)[:,None]+sizes[None,:]-2*x@scaled.T)/x.shape[1]))
            for j,k in enumerate(keys):
                best=int(d[j].argmin())
                row=dict(method=m,group=g,key=k,distance=round(float(d[j,best]),6),nearest=ids[best//2],flip=bool(best%2))
                if m in ('stage','folio'):
                    p=logs[k];v=p['backdrop']
                    if m=='folio':
                        z,a,b,*_,stats=synthesize(p);layers=[a,b]
                    else:z,layers,_,_,stats=prior(p,True)
                    assert stats==v['stats']
                    row.update(patches=patch(z,layers),sources=[q['id'] for q in v['sources']],
                        slots=len(v.get('slots',[])),layers=len(p['layers']))
                out.append(row)
            print(m,g,flush=True)
    save('novelty_rows',out)
def report():
    rows=read('novelty_rows')
    res={}
    for m in methods:
        v=[q for q in rows if q['method']==m]
        assert len(v)==224
        d=[q['distance'] for q in v]
        j=int(np.argmin(d))
        r=res[m]=dict(count=len(v),near=sum(t<.05 for t in d),min_p10_p50=np.percentile(d,[0,10,50]).round(6).tolist(),
            nearest=[v[j]['group'],v[j]['key'],v[j]['nearest']])
        if 'patches' in v[0]:
            a,b,c=np.sum([q['patches'] for q in v],axis=0)
            uses=Counter(k for q in v for k in q['sources'])
            r.update(patches=int(a),corr95=round(float(b/a),6),corr995=round(float(c/a),6),
                sources=len(uses),top=uses.most_common(4),uses=sum(uses.values()),
                nearest_in_sources=sum(q['nearest'] in q['sources'] for q in v))
            if m=='folio':
                for g in ['fresh','natural']:
                    t=[q for q in v if q['group']==g]
                    r[g]=dict(images=len(t),any=sum(q['slots']>0 for q in t),all=sum(0<q['layers']==q['slots'] for q in t),
                        matched=sum(q['slots'] for q in t),layers=sum(q['layers'] for q in t))
    print(res);save('novelty',res)
if __name__=='__main__':
    if '--report' not in sys.argv:run()
    report()
