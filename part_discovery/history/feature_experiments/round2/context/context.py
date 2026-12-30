"""Compare additive, tied pair, and explicit pair agreements. Run from relations/."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="1"
from pathlib import Path
import hashlib
import itertools
import json
import time
import sys
import numpy as np
import scipy.linalg as sla
from dataset import load, check, target
from relations import gather, links, XY, OFF, M, batches, info
from model import point

HERE=Path(__file__).resolve().parent
METHODS=("primary","additive","tied")
D=25*56
K=D+216
assert M==4100 and len(OFF)==24

def dump(path, data):
    p=HERE/path
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=1,allow_nan=False))
    tmp.replace(p)

def offsets():
    # Each row gives the source index of all 25 features for one destination site.
    ind=np.full((M,25),M,dtype='i')
    ind[:,0]=np.arange(M)
    for j,(p,q) in enumerate(links()): ind[q,j+1]=p
    return ind
SITES=offsets()

def pairs():
    # Order by level, distance, then eight center-neighbor pairs and 28 remaining pairs.
    return np.array([(level,r,i,j) for level in range(2) for r in range(3)
        for i,j in itertools.combinations([0]+list(range(1+8*r,9+8*r)),2)],'i')
PAIR=pairs()
assert PAIR.shape==(216,4)

def embed():
    with np.load('learned.npz') as f:
        # final row is a zero vector for out-of-frame positions
        v=[np.pad(f['v'+str(l)],((0,1),(0,0))) for l in range(2)]
    dots=[a@a.T for a in v]
    return v,dots

def get_sites(x,images,sites):
    z=np.pad(x,((0,0),(0,1),(0,0)),constant_values=-1)
    return z[images[:,None],SITES[sites],:]

def pair_terms(indices,dots):
    # Dot products over the two original centered embeddings. No learned metric.
    out=[]
    for l in range(2):
        _,_,a,b=PAIR[PAIR[:,0]==l].T
        ids=indices[:,:,l].T
        out.append(dots[l][ids[a],ids[b]].T)
    return np.concatenate(out,axis=1)

def dense(indices,v,dots):
    main=np.concatenate([vec[indices[:,:,l]] for l,vec in enumerate(v)],2)
    return np.hstack([main.reshape(len(main),D),pair_terms(indices,dots)])

def tied_projection():
    # Orthonormal basis for tied weights. ||P w||^2 = ||w||^2.
    P=np.zeros((216,12),'d')
    for i,(l,r,a,b) in enumerate(PAIR):
        P[i,6*l+2*r+int(a!=0)]=1
    return P/np.sqrt((P*P).sum(0,keepdims=True))

def fit(v,dots):
    ids=load('groups')['cal']; assert len(ids)==58
    # Use only calibration masks. Other masks are ignored.
    all_targets=load('targets')
    Y=np.stack([check(target(i,all_targets),XY[:,:2]) for i in ids])
    del all_targets
    x=gather(ids)
    rng=np.random.default_rng(618)
    b,q=np.nonzero(Y | (rng.random(Y.shape)<.125))
    selected=get_sites(x,b,q)
    y=Y[b,q].astype('d')
    weight=np.where(y==1,1.,8.)
    info("samples",len(y),"positive",int(y.sum()))
    A=dense(selected,v,dots)
    mu=(weight@A)/weight.sum()
    ym=weight@y/weight.sum()
    A-=mu
    A*=np.sqrt(weight).astype('f')[:,None]
    yc=np.sqrt(weight)*(y-ym)
    gram=(A.T@A).astype('d')
    rhs=A.T@yc
    del A
    penalty=.25*np.trace(gram[:D,:D])/D
    gram.flat[::K+1]+=penalty
    W=np.zeros((K,3),'d')
    W[:,0]=sla.solve(gram,rhs,assume_a='pos')
    W[:D,1]=sla.solve(gram[:D,:D],rhs[:D],assume_a='pos')
    P=tied_projection()
    cross=gram[:D,D:]@P
    tied=np.block([[gram[:D,:D],cross],[cross.T,P.T@gram[D:,D:]@P]])
    coef=sla.solve(tied,np.r_[rhs[:D],P.T@rhs[D:]],assume_a='pos')
    W[:,2]=np.r_[coef[:D],P@coef[D:]]
    intercept=ym-mu@W
    info('fit lambda',penalty)
    np.savez(HERE/'weights.npz',weights=W,intercept=intercept,methods=METHODS,
             offset_yx=np.array([(0,0),*OFF]),pair_order=PAIR,calibration=ids,
             penalty=penalty,fit_sites=np.stack([b,q],1))
    return W,intercept

def prepare(W,v):
    w=W[:D].reshape(25,56,3)
    return [vec@block for vec,block in zip(v,np.split(w,[24],axis=1))]

def scores(z,dots,table,W,bias):
    # Precompute contributions per word and offset so we need only 75 lookup
    # values per site per level, instead of rebuilding all 1,400 local columns.
    a=pair_terms(z,dots)@W[D:]
    for l,t in enumerate(table):
        a+=t[np.arange(25),z[:,:,l]].sum(1)
    return a+bias

def run(ids,model,v,dots,result):
    W,bias=model
    table=prepare(W,v)
    for step,ii in enumerate(batches(ids,5)):
        x=gather(ii)
        z=get_sites(x,np.repeat(np.arange(len(ii)),M),np.tile(np.arange(M),len(ii)))
        pred=scores(z,dots,table,W,bias)
        assert np.isfinite(pred).all()
        if step==0:
            np.testing.assert_allclose(pred[::301],dense(z[::301],v,dots)@W+bias,atol=2e-7)
        for i,values in zip(ii,pred.reshape(len(ii),M,3)):
            result[str(i)]={method:point(values[:,j]) for j,method in enumerate(METHODS)}
        if (step+1)%25==0:info('scored',len(result))
    dump('predictions.json',result)
    info('saved',len(result))

def main():
    start=time.monotonic()
    v,dots=embed()
    if '--resume' in sys.argv:
        with np.load(HERE/'weights.npz') as f:
            model=f['weights'],f['intercept']
        result=json.loads((HERE/'predictions.json').read_text())
    else:
        model=fit(v,dots)
        result={}
        groups=load('groups')
        run(groups['cars']+groups['reserve']+groups['bikes'],model,v,dots,result)
    blind_path=HERE.parent/'blind.json'
    if blind_path.exists():
        blind=json.loads(blind_path.read_text())
        assert not(set(blind)&set(sum(load('groups').values(),[])))
        todo=[i for i in blind if str(i) not in result]
        if todo:run(todo,model,v,dots,result)
    else:info("Repeat with --resume after blind.json is available.")
    print("Elapsed",round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
