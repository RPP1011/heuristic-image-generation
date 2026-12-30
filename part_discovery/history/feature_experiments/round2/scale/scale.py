"""Transfer scale-dependent appearance evidence from each view to all other views."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
from pathlib import Path
import functools,sys,time,json,hashlib
from relations import S,N,M,XY,DIR,fitnorm,normalize,batches,info,load,gather,view
from fast import fast
from model import labels,point

HERE=Path(__file__).resolve().parent
DISP=[(0,0)]+[(dy*r,dx*r) for r in [2,4] for dy,dx in DIR]
GROUP=[0]+[1]*8+[2]*8
DIMS=[24,32]
assert S==(60,84,120,168) and M==4100

@functools.lru_cache(None)
def mapping():
    """Edges indexed by displacement and source resolution, coarser first.
    Each edge joins a target q to the nearest source p. Skip missing sources.
    Relative position uses the target step in full-frame coordinates.
    """
    starts=np.cumsum([0]+[n*n for n in N])
    result=[]
    nsrc=np.zeros((3,M),np.float32)
    for j,(dy,dx) in enumerate(DISP):
        xy=XY[:,:2]+np.array([dx,dy])*3/XY[:,2:]
        edges=[]
        for s,n,start in zip(S,N,starts):
            a=np.floor(xy*s/3-4+0.5+1e-10).astype(int)
            inside=((a>=0)&(a<n)).all(1)
            for side,valid in enumerate([s<XY[:,2],s>XY[:,2]]):
                q=np.flatnonzero(inside&valid)
                if not len(q):continue
                p=start+a[q,1]*n+a[q,0]
                assert np.all(np.abs(XY[p,:2]-xy[q])<=1.5/s+1e-9)
                assert np.all(XY[p,2]==s) and np.all(XY[q,2]!=s)
                nsrc[GROUP[j],q]+=1
                edges.append((side,p,q))
        result.append(edges)
    return result,np.maximum(nsrc,1)

def learn(x,ref):
    st={}
    maps,count=mapping()
    for l,d in enumerate(DIMS):
        vec=ref['v'+str(l)]
        n=len(vec)
        a=x[:,:,l].astype(np.int32)
        tab=np.empty((3,len(DISP),n,d),'f')
        support=np.empty((2,len(DISP),n),'i')
        for j,edges in enumerate(maps):
            sums=[]
            counts=[]
            for side in [0,1]:
                p,q=[np.concatenate(b) for b in zip(*[(p,q) for h,p,q in edges if h==side])]
                joint=np.bincount((a[:,p]*n+a[:,q]).ravel(),minlength=n*n).reshape(n,n).astype('f')
                mass=joint.sum(1,keepdims=True)
                total=joint@vec
                tab[side,j]=total/(mass+32)
                support[side,j]=mass.ravel().astype('i')
                sums.append(total);counts.append(mass)
            tab[2,j]=sum(sums)/(sum(counts)+64)
        st['tab'+str(l)]=tab
        st['support'+str(l)]=support
        info('fit scale table',l)
    return st

def cross(x,st,subset=None):
    """Materialize primary and tied features for calibration and an independent scoring check."""
    maps,count=mapping()
    if subset is None:subset=np.arange(M)
    inverse=np.full(M,-1,dtype=int);inverse[subset]=np.arange(len(subset))
    out=np.zeros((2,3,len(x),len(subset),56),'f')
    for j,edges in enumerate(maps):
        g=GROUP[j]
        for side,p,q in edges:
            r=inverse[q];valid=r>=0
            r=r[valid];p=p[valid]
            for l,sli in enumerate([slice(0,24),slice(24,56)]):
                ids=x[:,p,l]
                tbl=st['tab'+str(l)]
                for idx,table in enumerate([side,2]):
                    out[idx,g,:,r,sli]+=tbl[table,j,ids.T]
    out/=count[None,:,None,subset,None]
    return out

def stats(ids,st):
    # Approximately 32k frozen discovery sites for block-wise normalization.
    x=gather(ids)
    subset=np.random.default_rng(219).choice(M,100,replace=False)
    values=np.concatenate([cross(a,st,subset) for a in batches(x,10)],axis=2)
    mu=[];sd=[]
    for row in values:
        m,s=fitnorm([z.reshape(-1,56) for z in row]);mu.append(m);sd.append(s)
    st['mu']=np.stack(mu);st['sd']=np.stack(sd)
    info('cross-view block scales',st['sd'])

def fit(ids,st,ref):
    targets=load('targets')
    y=labels(ids,targets).astype('f')
    y-=y.mean()
    b=392
    grams=np.zeros((2,b,b),'d')
    rhs=np.zeros((2,b),'d')
    sums=np.zeros((2,b),'d')
    x=gather(ids)
    for k in range(0,len(ids),5):
        batch=x[k:k+5]
        yy=y[k:k+5].ravel()
        baseline=view(normalize(fast(batch,ref),ref),'ordered')
        extra=cross(batch,st)
        for i in [0,1]:
            z=np.concatenate([baseline]+[(v-m)/s for v,m,s in zip(extra[i],st['mu'][i],st['sd'][i])],axis=2).reshape(-1,b)
            grams[i]+=z.T@z
            sums[i]+=z.sum(0,dtype='d')
            rhs[i]+=z.T@yy
    weights=[]
    for g,v,r in zip(grams,sums,rhs):
        g-=np.outer(v,v)/y.size
        g.flat[::b+1]+=.25*g.trace()/b
        weights.append(np.linalg.solve(g,r).astype('f'))
    st['weights']=np.stack(weights)
    info('frozen ridge fits')

def train():
    groups=load('groups')
    ref=dict(np.load('learned.npz'))
    st=learn(gather(groups['discover']),ref)
    stats(groups['discover'],st)
    fit(groups['cal'],st,ref)
    np.savez_compressed(HERE/'transfer.npz',**st)
    info('saved transfer.npz')

if __name__=='__main__' and sys.argv[1:] == ['fit']:train()

METHODS=['primary','tied','reversed','baseline']

def project(st):
    weights=st['weights'][:,224:].reshape(2,3,56)
    z=weights/st['sd'][:,:,None]
    bias=-(z*st['mu']).sum((1,2))
    lut=[]
    for l,sli in enumerate([slice(0,24),slice(24,56)]):
        v=st['tab'+str(l)]
        lut.append(np.stack([
            np.stack([v[s,j]@z[0,g,sli],v[2,j]@z[1,g,sli],v[1-s,j]@z[0,g,sli]],axis=-1)
            for j,g in enumerate(GROUP) for s in (0,1)
            ]))
    return lut,bias

def predict(x,st,ref,lut,bias,old):
    baseline=view(normalize(fast(x,ref),ref),'ordered')
    center=baseline@st['weights'][:,:224].T+bias[None,None,:]
    output=center[:,:,[0,1,0]].copy()
    maps,count=mapping()
    for r in range(3):
        val=np.zeros_like(output)
        for j,g in enumerate(GROUP):
            if g!=r:continue
            for side,p,q in maps[j]:
                a=lut[0][2*j+side,x[:,p,0]]
                b=lut[1][2*j+side,x[:,p,1]]
                val[:,q]+=a+b
        output+=val/count[r][None,:,None]
    return np.concatenate([output,(baseline@old)[:,:,None]],axis=-1)

def verify(x,st,ref,lut,bias,old):
    baseline=view(normalize(fast(x,ref),ref),'ordered')
    direct=cross(x,st)
    switch=st.copy()
    for l in (0,1):
        switch['tab'+str(l)]=st['tab'+str(l)][[1,0,2]]
    reverse=cross(x,switch)
    compressed=predict(x,st,ref,lut,bias,old)
    errors=[]
    for i,values in enumerate([direct[0],direct[1],reverse[0]]):
        j=i%2
        z=np.concatenate([baseline]+[(a-m)/s for a,m,s in zip(values,st['mu'][j],st['sd'][j])],axis=2)
        raw=z@st['weights'][j]
        err=float(np.max(np.abs(raw-compressed[:,:,i])))
        assert err<1e-6
        errors.append(err)
    return errors

def run():
    groups=load('groups')
    st=dict(np.load(HERE/'transfer.npz'));ref=dict(np.load('learned.npz'))
    lut,bias=project(st)
    old=np.load('readout.npz')['ridge_ordered']
    errors=verify(gather(groups['validate'][:3]),st,ref,lut,bias,old)
    info('scalar score errors',errors)
    rows={}
    for group in ['cars','reserve','bikes','blind']:
        if group=='blind':
            while not (HERE.parent/'blind.json').exists() or (HERE.parent/'blind.json').stat().st_size==0:
                time.sleep(3)
            ids=json.loads((HERE.parent/'blind.json').read_text())
            assert not set(ids).intersection(sum(groups.values(),[]))
        else:ids=groups[group]
        for subset in batches(ids,8):
            pred=predict(gather(subset),st,ref,lut,bias,old)
            assert pred.shape==(len(subset),M,4) and np.isfinite(pred).all()
            for i,line in zip(subset,pred):
                rows[str(i)]={name:point(v) for name,v in zip(METHODS,line.T)}
        info(group,len(rows))
        if group=='bikes':
            (HERE/'existing.json').write_text(json.dumps(rows,separators=(',',':')))
    tmp=HERE/'predictions.tmp'
    tmp.write_text(json.dumps(rows,separators=(',',':')))
    tmp.replace(HERE/'predictions.json')

if __name__=='__main__' and sys.argv[1:]==['predict']:run()

def diagnose():
    groups=load('groups')
    st=dict(np.load(HERE/'transfer.npz'));ref=dict(np.load('learned.npz'))
    values=[]
    for ids in batches(groups['validate'],4):
        x=gather(ids)
        center=np.concatenate([ref[f'v{l}'][x[:,:,l]] for l in (0,1)],axis=2)
        pred=cross(x,st)
        values.append(np.stack([((center-v)**2).sum(2).mean(1)
                                for v in [np.zeros_like(center),*pred[0],*pred[1]]],axis=1))
    a=np.concatenate(values)
    stats={'n':len(a),'zero':float(a[:,0].mean()),'rings':{}}
    for j,g in enumerate([0,2,4]):
        delta=a[:,4+j]-a[:,1+j]
        half=1.96*delta.std(ddof=1)/len(delta)**.5
        stats['rings'][g]={'primary':float(a[:,1+j].mean()),'tied':float(a[:,4+j].mean()),
                           'tied_minus_primary':float(delta.mean()),
                           'paired_95':[float(delta.mean()-half),float(delta.mean()+half)]}
    info('validation',stats)
    (HERE/'validation.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__' and sys.argv[1:]==['validate']:diagnose()
