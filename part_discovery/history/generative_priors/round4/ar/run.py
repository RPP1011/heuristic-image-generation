"""Linear 2-D autoregression with causal Gaussian scale mixtures. No neural layers."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np, json, time, argparse
from pathlib import Path
from functools import lru_cache
from scipy.special import logsumexp

ROOT=Path(__file__).resolve().parent
FILE=ROOT/'weights.npz'
H,W,D=53,53,12
S=H*W
R=3
ORDER=np.array([0,*range(3,12),1,2])
RESTORE=np.argsort(ORDER)
PARENT=[(y,x) for y in range(-R,0) for x in range(-R,R+1)]+[(0,x) for x in range(-R,0)]
NP=len(PARENT)
T=time.monotonic()
def log(*args):print(round(time.monotonic()-T,1),*args,flush=True)

@lru_cache(None)
def structure():
    """Valid parents and boundary pattern ID in the exact raster schedule."""
    groups={}
    for i in range(S):
        y,x=divmod(i,W)
        valid=tuple(j for j,(dy,dx) in enumerate(PARENT) if y+dy>=0 and 0<=x+dx<W)
        groups.setdefault(valid,[]).append(i)
    rows=[];schedule=[None]*S
    for k,(valid,sites) in enumerate(groups.items()):
        sites=np.asarray(sites)
        offsets=np.asarray([PARENT[j][0]*W+PARENT[j][1] for j in valid],int)
        pa=sites[:,None]+offsets[None,:]
        assert (pa>=0).all() and (pa<sites[:,None]).all()
        columns=np.asarray([j*D+l for j in valid for l in range(D)],int)
        rows.append((sites,pa,columns))
        for i,p in zip(sites,pa):schedule[i]=(k,p)
    return rows,schedule

def prepare(x):
    assert x.ndim==4 and x.shape[1:]==(H,W,D) and np.isfinite(x).all()
    return np.ascontiguousarray(x.reshape(-1,S,D)[:,:,ORDER],dtype='d')

def regression(a,penalty=3.5e-4,*,correct_cov=True):
    """Fit each conditional from the moments of complete interior windows."""
    n=len(a)
    mean=a.mean((0,1))
    offsets=np.array([dy*W+dx for dy,dx in PARENT]+[0])
    positions=np.arange(S).reshape(H,W)[R:,R:W-R].ravel()
    # Uniform sample of centers per image. All variables in a window share the same rows.
    rng=np.random.default_rng(3180)
    count=min(len(positions),768)
    size=(NP+1)*D
    cov=np.zeros((size,size))
    for j in range(0,n,12):
        b=a[j:j+12]
        idx=np.stack([rng.choice(positions,count,replace=False) for _ in b])
        block=b[np.arange(len(b))[:,None,None],idx[:,:,None]+offsets]-mean
        block=block.reshape(-1,size)
        cov+=block.T@block
    cov/=count*n
    cov.flat[::size+1]+=penalty
    state={'mean':mean,'penalty':np.asarray(penalty)}
    for k,(sites,parents,cols) in enumerate(structure()[0]):
        gram=cov[np.ix_(cols,cols)]
        rhs=cov[cols,-D:]
        coef=np.linalg.solve(gram,rhs)
        error_cov=cov[-D:,-D:]-rhs.T@coef
        # Evaluate residual covariance in the original, unpenalized data.
        if correct_cov:
            error_cov-=penalty*(coef.T@coef+np.eye(D))
            error_cov+=np.eye(D)*1.e-10
        chol=np.linalg.cholesky((error_cov+error_cov.T)/2)
        state['coef'+str(k)]=coef
        state['chol'+str(k)]=chol
    return state

def factors(state):
    mats=[]
    for k in range(len(structure()[0])):
        W0=state['coef'+str(k)]
        L=state['chol'+str(k)]
        mats.append((W0,L.T,np.linalg.inv(L).T,float(np.log(np.diag(L)).sum())))
    return mats

def whiten(state,a):
    """Triangular map x -> z with determinant exp(-logdet) per image."""
    out=np.empty_like(a)
    mats=factors(state)
    logdet=0.
    for (sites,pa,_),(coef,_,inv,ld) in zip(structure()[0],mats):
        logdet+=len(sites)*ld
        for j in range(0,len(a),8):
            b=a[j:j+8]-state['mean']
            target=b[:,sites,:]
            if pa.shape[1]:
                pred=b[:,pa,:].reshape(len(b)*len(sites),-1)@coef
                target-=pred.reshape(len(b),len(sites),D)
            out[j:j+len(b),sites,:]=(target.reshape(-1,D)@inv).reshape(len(b),len(sites),D)
    return out,logdet

def energy(z):
    return np.stack([np.square(z[...,:10]).mean(-1),np.square(z[...,10:]).mean(-1)],axis=-1)

@lru_cache(None)
def context_neighbors():
    offsets=[(0,-1,.42),(-1,0,.32),(-1,-1,.13),(-1,1,.13)]
    entries=[]
    for i in range(S):
        y,x=divmod(i,W)
        valid=[(i+dy*W+dx,w) for dy,dx,w in offsets if y+dy>=0 and 0<=x+dx<W]
        idx=np.array([j for j,_ in valid],int);weights=np.array([w for _,w in valid])
        entries.append((idx,weights/weights.sum() if len(valid) else weights))
    return entries

def context(e):
    # Each gate uses only realized residuals at preceding sites. First site has a separate model.
    out=np.zeros_like(e)
    z=np.log(e+1.e-7)
    for i,(p,w) in enumerate(context_neighbors()):
        if len(p):out[:,i]=(z[:,p,:]*w[None,:,None]).sum(1)
    return out

def scale_mixture(e,d,k=5):
    """EM on mean squared whitened error with spherical variances in each hidden state."""
    e=np.asarray(e).reshape(-1,1)
    var=np.maximum(1.e-6,np.quantile(e,([.04,.19,.47,.8,.97] if k==5 else np.linspace(.1,.9,k))))
    p=np.ones(k)/k
    for _ in range(16):
        scores=(np.log(p)-.5*d*np.log(var))-.5*d*e/var
        scores-=scores.max(1,keepdims=True)
        post=np.exp(scores)
        post/=post.sum(1,keepdims=True)
        counts=post.sum(0)
        p=(counts+.25)/(len(e)+k*.25)
        var=np.maximum((post.T@e).ravel()/np.maximum(counts,1.e-10),1.e-6)
    return np.stack([p,var])

def gate(state,ctx,which,e0=None):
    if which==0:return np.searchsorted(state['cut0'],ctx[...,0])
    return np.searchsorted(state['cut1'],ctx[...,1])*6+np.searchsorted(state['cut2'],e0)

def fit(x,*,legacy=False):
    a=prepare(x)
    st=regression(a,2.e-6,correct_cov=False) if legacy else regression(a)
    log('linear fit',len(a))
    z,ld=whiten(st,a)
    e=energy(z)
    del z,a
    log('standardized residual power',e.mean((0,1)),'logdet',ld)
    ctx=context(e)
    st['cut0']=np.quantile(ctx[:,1:,0],np.arange(1,16)/16)
    st['cut1']=np.quantile(ctx[:,1:,1],np.arange(1,10)/10)
    st['cut2']=np.quantile(e[:,1:,0],np.arange(1,6)/6)
    for l,(d,n) in enumerate([(10,16),(2,60)]):
        index=gate(st,ctx,l,e[...,0])
        index[:,0]=n
        st['mix'+str(l)]=np.stack([scale_mixture(e[...,l][index==i],d) if np.count_nonzero(index==i)>=50 else scale_mixture(e[:,0,l],d) for i in range(n+1)])
        log('fitted',l)
    return st

def save(state,path=FILE):
    np.savez_compressed(path,**state)
def load(path=FILE):
    with np.load(path,allow_pickle=False) as f:return dict(f)

def _scores(state,x):
    for j in range(0,len(x),24):
        z,ld=whiten(state,prepare(x[j:j+24]))
        e=energy(z)
        ctx=context(e)
        nll=np.full(len(z),ld)
        for l,d in enumerate((10,2)):
            idx=gate(state,ctx,l,e[...,0])
            idx[:,0]=-1
            table=state['mix'+str(l)][idx]
            p,var=table[...,0,:],table[...,1,:]
            logs=np.log(p)-.5*d*(np.log(2*np.pi*var)+e[...,l,None]/var)
            nll-=logsumexp(logs,axis=-1).sum(1)
        normal=ld+.5*(S*D*np.log(2*np.pi)+np.square(z).sum((1,2)))
        yield np.stack([nll,normal],axis=-1)/(D*S*np.log(2))

def scores(state,x):
    return np.concatenate(list(_scores(state,x)),axis=0)

def bits(state,x):
    return scores(state,x)[:,0]

def sample(state,n,seed,normal=False,trace=False):
    rng=np.random.default_rng(seed)
    a=np.empty((n,S,D),'d')
    history=np.zeros((n,S,2))
    mats=factors(state)
    if trace: residuals=np.empty_like(a)
    for i,((k,p),(h,w)) in enumerate(zip(structure()[1],context_neighbors())):
        coef,cholT,_,_=mats[k]
        z=rng.standard_normal((n,D))
        if not normal:
            ctx=(history[:,h]*w[None,:,None]).sum(1)
            for l,sl in enumerate((slice(0,10),slice(10,12))):
                e0=np.square(z[:,:10]).mean(1) if l==1 else None
                idx=gate(state,ctx,l,e0) if i else np.full(n,-1,int)
                tbl=state['mix'+str(l)][idx]
                choice=(rng.random((n,1))>np.cumsum(tbl[:,0,:],axis=1)[:,:-1]).sum(1)
                z[:,sl]*=np.sqrt(tbl[np.arange(n),1,choice])[:,None]
            history[:,i]=np.log(energy(z)+1.e-7)
        if trace: residuals[:,i]=z
        a[:,i]=z@cholT
        if len(p):a[:,i]+=a[:,p].reshape(n,-1)@coef
    assert np.isfinite(a).all()
    out=(a+state['mean'])[:,:,RESTORE].reshape(n,H,W,D)
    return (out,residuals) if trace else out

def main():
    from round4.shared import grids
    parser=argparse.ArgumentParser()
    parser.add_argument('--fit',action='store_true',help='refit before validating')
    args=parser.parse_args()
    if args.fit:
        save(fit(grids('discover')))
    s=load()
    values=scores(s,grids('validate'))
    result={'n':len(values),'mixture':values[:,0].mean(),'gaussian':values[:,1].mean(),
            'win_count':int((values[:,0]<values[:,1]).sum()),
            'bits_per_dimension':values.tolist()}
    (ROOT/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    log({k:v for k,v in result.items() if k!='bits_per_dimension'})

if __name__=='__main__':main()
