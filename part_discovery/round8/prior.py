"""Coarse-to-fine conditional Gaussian experts. All positions on each scale share parameters."""
from round8.transform import *
from time import monotonic
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from round8.bench import metrics
T=monotonic()
def log(*v):print(round(monotonic()-T,2),*v,flush=True)
def params(d,l):return {k.split('_',1)[1]:v for k,v in d.items() if k.startswith(str(l)+'_')}
def prep(p):
    n,h,_,k=p.shape
    a=p.reshape(-1,16)
    if h==1:return a
    b=np.pad(p[...,:4],((0,0),(1,1),(1,1),(0,0)),mode='edge')
    ns=np.concatenate([b[:,i:i+h,j:j+h]-p[...,:4] for i,j in [(1,0),(1,2),(0,1),(2,1)]],axis=3)
    return np.column_stack([a,ns.reshape(len(a),-1)])
def key(x):
    # Include local variation so that smooth and textured areas can have different noise scales.
    r=np.log(.08+np.sqrt((x[:,3:16]**2).mean(1,keepdims=True)))
    return np.column_stack([x[:,:8]*.65,2.5*r])
def assign(x,c):
    t=key(x);return np.argmin(cdist(t,c,'sqeuclidean'),axis=1)
def cov(x,shrink=.12):
    a=x.T@x/len(x)
    return np.linalg.cholesky((1-shrink)*a+shrink*np.diag(np.diag(a))+.001*np.eye(len(a))).astype('f')
def fit(p,d,k,rng):
    x=prep(p);y=d.reshape(len(x),-1)
    m=x.mean(0);sd=np.maximum(x.std(0),.0001);x=(x-m)/sd
    c,_=kmeans2(key(x),k,iter=15,minit='++',seed=rng)
    idx=assign(x,c);freq=np.bincount(idx,minlength=k)
    # Remove tiny contexts, then reassign.
    c=c[freq>=75]
    if not len(c):c=np.zeros((1,key(x).shape[1]),'f')
    idx=assign(x,c)
    reg=[];chol=[];xm=[];xr=[]
    for i in range(len(c)):
        z=x[idx==i].astype('d');b=y[idx==i].astype('d')
        if p.shape[1]==1:
            xm.append(z.mean(0));xr.append(cov(z-z.mean(0)))
        z=np.column_stack([np.ones(len(z)),z])
        A=np.linalg.solve(z.T@z+len(z)*np.diag([0]+[.15]*(z.shape[1]-1)),z.T@b)
        reg.append(A);chol.append(cov(b-z@A))
    return dict(m=m,sd=sd,c=c.astype('f'),freq=np.bincount(idx,minlength=len(c)),reg=np.array(reg,'f'),chol=np.array(chol,'f'),
        xm=np.array(xm,'f'),xr=np.array(xr,'f'),mean=y.mean(0),std=np.maximum(y.std(0),.01))
def evaluate(p,model,rng=None,d=None,scale=1.,expert=None):
    x=(prep(p)-model['m'])/model['sd']
    idx=assign(x,model['c']) if expert is None else expert
    x=np.column_stack([np.ones(len(x),'f'),x])
    u=np.empty((len(x),len(model['mean'])),'f')
    if d is not None:y=d.reshape(u.shape);nll=0.
    for i in range(len(model['c'])):
        mask=idx==i
        if not mask.any():continue
        mu=x[mask]@model['reg'][i]
        if 'weight' in model:
            mu=model['mean']+model['weight']*(mu-model['mean'])
        L=model['chol'][i]
        u[mask]=mu
        if rng is not None:
            u[mask]+=scale*rng.normal(size=mu.shape).astype('f')@L.T
        if d is not None:
            noise=np.linalg.solve(L,(y[mask]-mu).T)
            nll+=len(mu)*np.log(np.diag(L)).sum()+.5*float(np.square(noise).sum())
    if d is not None:
        ref=y-model['mean'];sd=model['std']
        base=len(x)*np.log(sd).sum()+.5*float(np.square(ref/sd).sum())
        return dict(residual_variance_explained=float(1-np.mean((y-u)**2)/np.mean(ref**2)),
            likelihood_gain_bits_per_coefficient=float((base-nll)/(y.size*np.log(2))))
    return u.reshape(*p.shape[:3],-1)
def synth(s,model,n,seed,noise=1.,given=None):
    rng=np.random.default_rng(seed)
    root=params(model,128);w=root['freq']/root['freq'].sum()
    c=rng.choice(len(w),size=n,p=w)
    v=rng.normal(size=(n,16)).astype('f')
    p=(np.einsum('ijk,ik->ij',root['xr'][c],v)+root['xm'][c])*root['sd']+root['m']
    p=p.reshape(n,1,1,16)
    if given is not None:p,details=split(given)
    for l in LEVELS[::-1]:
        if given is not None and l>=64:d=details[l]
        else:d=evaluate(p,params(model,l),rng=rng if noise else None,scale=noise,expert=c if l==128 else None)
        p=step(p,d,s,l)
    return out(ungroup(p))
def iid(s,n,seed):
    v=np.random.default_rng(seed).normal(size=(n,M)).astype('f')
    return out(inverse(v*s['treesd']+s['treemu'],s))
def train(s,a,calibration=None):
    model={};rng=np.random.default_rng(883)
    v=group(a.astype('f'))
    validation={}
    if calibration is not None:forward(calibration,s,pairs=validation)
    for l in LEVELS:
        q=(group(v)-s['m%d'%l])@s['p%d'%l];v=q[...,:16].copy()
        del q
        cap=max(1,96000//(H//l)**2)
        ix=rng.choice(len(v),size=min(cap,len(v)),replace=False)
        if l==4:src=group(a[ix].astype('f'))
        else:src=prev[ix]
        d=((group(src)-s['m%d'%l])@s['p%d'%l])[...,16:]
        k={128:8,64:16,32:32,16:48,8:48,4:48}[l]
        fitmodel=fit(v[ix],d,k,rng)
        if l in validation:
            x,y=validation[l];delta=evaluate(x,fitmodel)-fitmodel['mean']
            w=np.clip(np.sum((y-fitmodel['mean'])*delta)/max(float(np.square(delta).sum()),.001),0,1)
            fitmodel['weight']=np.float32(w)
            log('calibration',l,float(w))
        model.update({str(l)+'_'+k:v for k,v in fitmodel.items()})
        log('fit',l,'sites',int(np.prod(d.shape[:3])),'experts',len(fitmodel['freq']))
        prev=v
    return model
def assess(s,m,a):
    paired={};v=forward(a,s,pairs=paired);results={}
    for l,(p,d) in paired.items():
        results[l]=evaluate(p,params(m,l),d=d)
    # Only the 256 coarsest coefficients pass into the completion branch.
    v[:,256:]=0
    mu=np.tile(s['treemu'],(len(v),1));mu[:,:256]=v[:,:256]
    simple=out(inverse(mu,s));pred=synth(s,m,len(v),213,noise=0,given=v)
    raw=synth(s,{k:v for k,v in m.items() if not k.endswith('_weight')},len(v),213,noise=0,given=v)
    keys={'simple':simple,'predicted':pred,'raw':raw}
    scores={}
    for k,x in keys.items():
        results[k]={}
        for name,val in metrics(a,x).items():scores[k+'_'+name]=val;results[k][name]=float(val.mean())
    results['wins']=int((scores['predicted_psnr']>scores['simple_psnr']).sum())
    return results,keys,scores
def main():
    s=dict(np.load(D/'state.npz'));a=np.load(W/'all.npy',mmap_mode='r')
    m=train(s,a[:1792],a[1792:2048])
    np.savez_compressed(D/'prior.npz',**m)
    results,pics,scores=assess(s,m,a[2048:])
    print(results,flush=True)
    (D/'prediction.json').write_text(json.dumps(results,indent=2))
    np.savez_compressed(D/'prediction.npz',**scores,**{k:v[:12] for k,v in pics.items()})
    samples=dict(conditional=synth(s,m,128,8077),independent=iid(s,128,8077))
    np.savez_compressed(D/'generated.npz',**samples)
    save(W/'draw.png',grid(np.vstack([a[2048:2052],pics['predicted'][:4],samples['conditional'][:4],samples['independent'][:4]]),4))
    log('done')
if __name__=='__main__':main()
