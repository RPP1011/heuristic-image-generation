"""Offset-conditioned votes between frozen Gaussian words and between composition IDs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='1'
import time,sys,functools
from dataset import *
S=(288,) if os.getenv("WHEEL_FINE_ONLY")=="1" else (60,84,120,168)
N=[s//3-7 for s in S]
M=sum(n*n for n in N)
R=(2,4,8)
DIR=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
OFF=[(r*dy,r*dx) for r in R for dy,dx in DIR]
START=time.time()
def info(*args):print(round(time.time()-START,1),*args,flush=True)
def coords():
    rows=[]
    for s,n in zip(S,N):
        y,x=np.mgrid[:n,:n]
        rows.append(np.stack([(x.ravel()+4)*3/s,(y.ravel()+4)*3/s,np.full(n*n,s)],1))
    return np.concatenate(rows)
XY=coords()
def read(i):
    with np.load(f'cache/{i}.npz') as d:
        return np.concatenate([np.stack([d['a'+str(s)][2:-2,2:-2].ravel(),d['b'+str(s)].ravel()],1) for s in S])
def gather(ids):
    return np.stack([read(i) for i in ids])
@functools.lru_cache(None)
def links():
    # p is the source of a vote, q is its destination. Neither wraps at the image boundary.
    starts=np.cumsum([0]+[n*n for n in N])
    index=[]
    for dy,dx in OFF:
        ids=[]
        for n,start in zip(N,starts):
            y,x=np.mgrid[:n,:n];a=y+dy;b=x+dx
            ids.append(np.where((a>=0)&(b>=0)&(a<n)&(b<n),start+a*n+b,-1).ravel())
        p=np.concatenate(ids);q=np.where(p>=0)[0]
        index.append((p[q],q))
    return index
def learn(X):
    d=np.load('vocabulary.npz')
    model={}
    for l in range(2):
        v=d[f'w{l}'];k=len(v)
        a=X[:,:,l].astype('i')
        freq=np.bincount(a.ravel(),minlength=k)
        mu=freq@v/freq.sum()
        v=(v-mu).astype('f')
        table=[];pooled=[];support=[]
        for j,(p,q) in enumerate(links()):
            # Estimates of the mean centered target vector at each displacement.
            joint=np.bincount((a[:,p]*k+a[:,q]).ravel(),minlength=k*k).reshape(k,k).astype('f')
            mass=joint.sum(1,keepdims=True)
            total=joint@v
            table.append(total/(mass+32))
            support.append(mass[:,0])
            if j%8==0:ps=total.copy();pm=mass.copy()
            else:ps+=total;pm+=mass
            if j%8==7:pooled.append(ps/(pm+8*32))
        model['v'+str(l)]=v
        model['t'+str(l)]=np.stack(table)
        model['bag'+str(l)]=np.stack(pooled)
        model['support'+str(l)]=np.stack(support).astype('i')
    return model
def blocks(X,st):
    # Each pair table casts one directed vote for the central feature, then
    # an average pools available votes within a radius, independently per view.
    values=[[],[],[]]
    for l in range(2):
        a=X[:,:,l];v=st['v'+str(l)]
        values[0].append(v[a])
    center=np.concatenate(values[0],axis=2)
    for h in range(len(R)):
        groups=[[],[]]
        count=np.zeros(M,'f')
        for p,q in links()[8*h:8*h+8]:count[q]+=1
        for l in range(2):
            a=X[:,:,l];v=st['v'+str(l)]
            direct=np.zeros((*a.shape,v.shape[1]),'f')
            bag=np.zeros_like(direct)
            for j,(p,q) in enumerate(links()[8*h:8*h+8]):
                ids=a[:,p]
                direct[:,q]+=st['t'+str(l)][h*8+j,ids]
                bag[:,q]+=st['bag'+str(l)][h,ids]
            groups[0].append(bag/np.maximum(count,1)[None,:,None])
            groups[1].append(direct/np.maximum(count,1)[None,:,None])
        for i,g in enumerate(groups):values[i+1].append(np.concatenate(g,axis=2))
    return [center]+values[1]+values[2]
def fitnorm(xs):
    mu=np.stack([x.mean(0,dtype='d') for x in xs]).astype('f')
    sd=np.stack([((x-m)**2).sum(1).mean()**.5 for x,m in zip(xs,mu)]).astype('f')
    return mu,sd
def normalize(xs,st):
    return [(x-m)/s for x,m,s in zip(xs,st['mu'],st['sd'])]
ARMS={'center':[0],'pooled':[0,1,2,3],'ordered':[0,4,5,6]}
def view(z,arm):return np.concatenate([z[k] for k in ARMS[arm]],axis=-1)
def batches(X,n=6):
    for i in range(0,len(X),n):yield X[i:i+n]
def validate(x,st):
    vals=[]
    for batch in batches(x):
        c,*rest=blocks(batch,st)
        vals.append(np.stack([((c-a)**2).sum(2).mean(1) for a in [np.zeros_like(c)]+rest],1))
    a=np.concatenate(vals);results={}
    for j,r in enumerate(R):
        delta=(a[:,j+1]-a[:,j+4])/a[:,0]*100
        results[r]=dict(base=float(a[:,0].mean()),pooled=float(a[:,j+1].mean()),ordered=float(a[:,j+4].mean()),
                        gain_pct_of_baseline=float(delta.mean()),ci_half=float(1.96*delta.std()/len(a)**.5))
    save('missing',results);info('prediction',results)
def cluster(x,rng,k=512):
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)
    c=x[rng.choice(len(x),k,replace=False)]
    for _ in range(10):
        y=np.concatenate([(a@c.T).argmax(1) for a in batches(x,4096)])
        order=y.argsort()
        j,first=np.unique(y[order],return_index=True)
        means=np.add.reduceat(x[order],first,axis=0)
        c[j]=means/np.maximum(np.linalg.norm(means,axis=1,keepdims=True),1e-7)
    return c
def discover():
    groups=load('groups')
    X=gather(groups['discover']);info('loaded',X.shape)
    st=learn(X);info('learned')
    np.savez('offsets.npz',**st)
    validate(gather(groups['validate']),st)
    rng=np.random.default_rng(147)
    samples=[[] for _ in range(7)]
    for a in batches(X):
        ix=rng.integers(M,size=(len(a),128))
        for x,out in zip(blocks(a,st),samples):out.append(x[np.arange(len(a))[:,None],ix].reshape(-1,56))
    samples=[np.concatenate(q) for q in samples]
    st['mu'],st['sd']=fitnorm(samples)
    z=normalize(samples,st)
    for arm in ARMS:
        st['cluster_'+arm]=cluster(view(z,arm),np.random.default_rng(1945))
        info('learned 512 parents',arm)
    np.savez('learned.npz',**st)
if __name__=='__main__':discover()
