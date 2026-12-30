"""A scene mixture over signed low modes and log-radial high-band energies."""
from pathlib import Path
import numpy as np
from scipy.special import gammaln,logsumexp

ROOT=Path(__file__).resolve().parent
S,C=53,12
D=S*S*C
NCOMP=10
ORDER=[(0,0)]*3+[(i,d-i) for d in (1,2,3) for i in range(d+1)]
Y,X=np.indices((S,S))
LOW=(X+Y<=4)
H=np.flatnonzero(~LOW.ravel())
Q=int(LOW.sum())*C
# Frequency shells and sectors around horizontal, diagonal and vertical axes.
R=np.searchsorted([8,14,24,40,62],(X+Y).ravel()[H])
A=1+(Y>2*X).ravel()[H].astype(int)-(X>2*Y).ravel()[H].astype(int)
G=((R*3+A)[:,None]*5+np.array([0,1,1,2,2,3,3,3,4,4,4,4])).ravel()
SORT=np.argsort(G)
COUNT=np.bincount(G)
START=np.cumsum(COUNT)-COUNT
assert min(COUNT)>0
LOG_AREA=np.log(2)+COUNT*.5*np.log(np.pi)-gammaln(COUNT*.5)
LOG2PI=np.log(2*np.pi)
def basis():
    phase=np.pi*(np.arange(S)[:,None]+.5)*np.arange(S)[None,:]/S
    c=np.cos(phase)
    t=np.sin(phase)
    t[:,0]=(-1.)**np.arange(S) # unpaired Nyquist in slot zero for odd channels
    return tuple(a/np.linalg.norm(a,axis=0) for a in (c,t))
B=basis()
def transform(x,inverse=False):
    """Orthogonal separable transforms. Sine modes align odd filter responses."""
    x=np.asarray(x,dtype='d')
    assert x.shape[1:]==(S,S,C)
    out=np.empty(x.shape,dtype='d')
    for c,(i,j) in enumerate(ORDER):
        u,v=B[i%2],B[j%2]
        a=np.ascontiguousarray(x[...,c])
        out[...,c]=u@a@v.T if inverse else u.T@a@v
    return out

def whiten(y,L):
    # row-notation equivalent of solving L z = y at each frequency
    z=y.reshape(len(y),S*S,C).transpose(1,0,2)@np.linalg.inv(L).transpose(0,2,1)
    return z.transpose(1,0,2)
def unwhiten(z,L):
    y=z.transpose(1,0,2)@L.transpose(0,2,1)
    return y.transpose(1,0,2).reshape(len(z),S,S,C)
def logdiag(L):
    return np.log(np.diagonal(L,axis1=-1,axis2=-2)).sum(-1)
def radius(a):
    return np.sqrt(np.add.reduceat(np.square(a[:,SORT]),START,axis=1))
def latent(z):
    low=z[:,LOW.ravel()].reshape(len(z),Q)
    high=z[:,H].reshape(len(z),-1)
    with np.errstate(divide='ignore'):
        # log RMS is log radius shifted by a constant
        log_r=np.log(radius(high))
    return np.column_stack([low,log_r-.5*np.log(COUNT)]),log_r
def partition(u,k):
    if k==1:return np.zeros(len(u),int)
    summary=u[:,Q:].reshape(len(u),6,3,5)
    # Background color, broad luminance gradients, chroma, contrast and detail.
    j=np.flatnonzero(LOW.ravel())
    ind=[n*C+c for n,f in enumerate(j) for c in ([0,1,2] if not f else [0]) if sum(divmod(f,S))<=2]
    a=np.column_stack([u[:,ind],summary.mean((1,2)),summary.mean((2,3))])
    a=(a-a.mean(0))/np.maximum(a.std(0),1e-8)
    a[:,0:3]*=1.55
    a[:,3:len(ind)]*=1.4
    a[:,len(ind)+5:]*=.55
    rng=np.random.default_rng(494)
    best=np.inf
    for trial in range(20):
        centers=a[rng.choice(len(a),k,replace=False)]
        for _ in range(25):
            d=((a[:,None]-centers[None])**2).sum(-1)
            lab=d.argmin(1)
            cnt=np.bincount(lab,minlength=k)
            if min(cnt)==0:break
            new=np.stack([a[lab==i].mean(0) for i in range(k)])
            if np.array_equal(centers,new):break
            centers=new
        val=d.min(1).sum()+20*np.maximum(10-cnt,0).sum()
        if min(cnt)>=2 and val<best:
            best=val
            result=lab
    return result

def fit(x,k=NCOMP):
    y=transform(x).reshape(len(x),S*S,C).transpose(1,0,2)
    moment=y.transpose(0,2,1)@y/len(x)
    # Small scale-aware shrinkage toward the diagonal to retain full support.
    idx=np.arange(C)
    moment[:,idx,idx]=1.003*moment[:,idx,idx]+1e-10
    L=np.linalg.cholesky(moment)
    del y
    z=whiten(transform(x),L)
    u,_=latent(z)
    if not np.isfinite(u).all():raise ValueError('zero training shell')
    lab=partition(u,k)
    mean=np.stack([u[lab==j].mean(0) for j in range(k)])
    counts=np.bincount(lab)
    residual=u-mean[lab]
    pooled=residual.T@residual/(len(u)-k)
    prior=.68*pooled+.32*np.diag(np.diag(pooled))+1e-9*np.eye(len(pooled))
    factors=[]
    for j in range(k):
        a=residual[lab==j]
        cov=(a.T@a+100*prior)/(len(a)-1+100)
        factors.append(np.linalg.cholesky(cov))
    return dict(L=L,mean=mean,chol=np.stack(factors),p=counts/len(x))
def save(state,name='weights'):
    np.savez_compressed(ROOT/(name+'.npz'),**state)
def load(name='weights'):
    with np.load(ROOT/(name+'.npz')) as f:return dict(f)

def sample(state,n,seed):
    rng=np.random.default_rng(seed)
    labels=rng.choice(len(state['p']),n,p=state['p'])
    u=state['mean'][labels]
    for j,chol in enumerate(state['chol']):
        flag=labels==j
        u[flag]+=rng.standard_normal((flag.sum(),len(chol)))@chol.T
    z=np.empty((n,S*S,C))
    z[:,LOW.ravel()]=u[:,:Q].reshape(n,-1,C)
    a=rng.standard_normal((n,len(G)))
    a*=(np.exp(u[:,Q:])*np.sqrt(COUNT)/radius(a))[:,G]
    z[:,H]=a.reshape(n,-1,C)
    return transform(unwhiten(z,state['L']),True).astype('f')
def logmix(state,u):
    values=[]
    for p,m,L in zip(state['p'],state['mean'],state['chol']):
        v=np.linalg.solve(L,(u-m).T)
        values.append(np.log(p)-.5*len(m)*LOG2PI-logdiag(L)-.5*(v*v).sum(0))
    return logsumexp(values,axis=0)
def bits(state,x):
    z=whiten(transform(x),state['L'])
    u,log_r=latent(z)
    valid=np.isfinite(u).all(1)
    logp=np.full(len(x),-np.inf)
    # dx = |det L| prod_g [A_g r_g^d_g] du dP(uniform direction)
    logp[valid]=logmix(state,u[valid])-logdiag(state['L']).sum()-LOG_AREA.sum()-log_r[valid]@COUNT
    return -logp/(D*np.log(2))
def gaussian_bits(state,x):
    z=whiten(transform(x),state['L'])
    return (.5*((z*z).sum((1,2))+D*LOG2PI)+logdiag(state['L']).sum())/(D*np.log(2))
def main():
    from round4.shared import grids
    import json
    x=grids('discover')
    state=fit(x)
    save(state)
    print('mixture fractions',state['p'],flush=True)
    control=fit(x,k=1)
    save(control,'single')
    test=grids('validate')
    scores=dict(mixture=bits(state,test),single=bits(control,test),gaussian=gaussian_bits(state,test))
    report={}
    for name,v in scores.items():
        diff=v-scores['mixture']
        report[name]=dict(mean=float(v.mean()),delta_vs_mixture=float(diff.mean()),
                          paired_half95=float(1.96*diff.std(ddof=1)/len(v)**.5),per_image=v.tolist())
        print(name,report[name]['mean'],report[name]['delta_vs_mixture'],report[name]['paired_half95'],flush=True)
    (ROOT/'validate.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
