"""Fit empirical joint control values and compare joint draws with independent marginals."""
import json,sys
from pathlib import Path
import numpy as np
from plan import read,save,sha
from tessera import Tessera,Forest,unpack
from functools import lru_cache

def fit_codes():
    from fit import observations,Bank,covariances,principal
    base=Bank();lib=Forest();out={}
    for kind,views in sorted(lib.db.items()):
        for j,view in enumerate(views):
            if len(view['samples'])!=7:continue
            key=kind+'_'+str(j)
            info,parts=unpack(lib.record(key))
            v,flips=observations(base,info['ids'])
            assert flips==info['flip']
            avg=v.mean(0);v-=avg
            _,axis=principal(covariances(v,avg).sum((0,1)))
            a=(v*axis[:,None,None,None]).sum(0)
            assert np.array_equal(parts[1],np.clip(np.rint(a/np.sqrt(6)),-127,127))
            v-=axis[:,None,None,None]*a
            cov=covariances(v,avg)
            cols=[axis]
            for _,(x,y,w,h),_,_ in info['rows'][2:]:
                _,local=principal(cov[y:y+h,x:x+w].sum((0,1)))
                cols.append(local)
            codes=np.stack(cols,1)*np.sqrt(6)
            assert abs(codes.mean(0)).max()<1e-5 and abs(codes.std(axis=0,ddof=1)-1).max()<1e-5
            out[key]=codes.round(6).tolist()
    save('codes',out)
    print('CODES',len(out))
@lru_cache(1)
def codes():return read('codes')
def couple(q,arm):
    op=q['tree']
    if len(op['shape'])!=5:return
    rng=np.random.default_rng(q['grain_seed']+726683)
    a=np.array(codes()[op['key']])
    i,j=rng.choice(7,size=2,replace=False)
    offsets=rng.choice(np.arange(1,7),size=4,replace=False)
    values=[]
    for k in range(5):
        off=int(offsets[k-1]) if k and arm=='independent' else 0
        values.append(round(.75*a[(i+off)%7,k]+.25*a[(j+off)%7,k],6))
    op.update(shape=values,color=values.copy(),sampling=arm)
    # Keep JSON types ordinary for replay and downstream callers.
    op['shape']=list(map(float,op['shape']));op['color']=op['shape'].copy()
class Coupled(Tessera):
    def __init__(self,arm):
        assert arm in ('independent','coupled')
        super().__init__()
        self.arm72=arm
    def plan(self,text,seed):
        p=super().plan(text,seed)
        p['method72']=self.arm72
        for q in p['layers']:
            if 'tree' in q:couple(q,self.arm72)
        return p

def render():
    from stream import encode
    from time import perf_counter
    import resource
    base=Path('empirical')
    for g in ('natural','fresh'):
        hashes={}
        rows=read(g+'_tessera')
        prompts=read('natural' if g=='natural' else 'holdout')
        for m in ['independent','coupled']:
            e=Coupled(m);h=hashes[m]={}
            out=base/g/m;out.mkdir(exist_ok=True,parents=True)
            for k,r in rows.items():
                start=perf_counter()
                p=e.plan(prompts[int(k[:2])]['text'],r['seed'])
                assert json.loads(json.dumps(p.get('framing')))==r['frame']
                for q,u in zip(p['layers'],r['layers']):
                    assert all(q[c]==u[c] for c in ['x','y','extent','kind','donors'])
                    if 'tree' in q:assert q['tree']['ids']==u['tree']['ids']
                b=encode(e.render(p))
                (out/(k+'.png')).write_bytes(b)
                elapsed=perf_counter()-start
                assert b[16:24]==(1024).to_bytes(4,'big')*2
                digest=sha(b)
                if not any(len(q.get('tree',{}).get('shape',[]))==5 for q in p['layers']):assert digest==r['sha']
                h[k]=[digest,round(elapsed*1000,3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024]
            print(g,m,len(h),flush=True)
        save('empirical/'+g+'_hashes',hashes)

if __name__=='__main__':
    if 'fit' in sys.argv:fit_codes()
    if 'render' in sys.argv:render()
