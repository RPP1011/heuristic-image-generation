"""Learn readouts and generate point predictions. No test targets are used here."""
from fast import *
import hashlib
def labels(ids,annotations):
    return np.stack([check(target(i,annotations),XY[:,:2]) for i in ids])
def apply_proto(z,c):
    # Highest cosine per parent and per frame over every site and scale.
    n,m,d=z.shape
    norm=z.reshape(-1,d)
    norm=norm/np.maximum((norm**2).sum(1,keepdims=True)**.5,1e-7)
    return (norm@c.T).reshape(n,m,-1).argmax(1)
def fit(X,Y,st):
    blocks0=[[] for _ in range(7)]
    votes={a:[] for a in ARMS}
    for batch in batches(X,4):
        z=normalize(fast(batch,st),st)
        for buf,val in zip(blocks0,z):buf.append(val.copy())
        for arm in ARMS:
            votes[arm].append(apply_proto(view(z,arm),st['cluster_'+arm]))
    z=[np.concatenate(a) for a in blocks0]
    w={};ids={}
    for arm in ARMS:
        v=np.concatenate(votes[arm])
        counts=Y[np.arange(len(Y))[:,None],v].sum(0)
        k=int(counts.argmax())
        ids[arm]={'chosen':k,'calibration_hits':int(counts[k])}
        w['parent_'+arm]=st['cluster_'+arm][k]
        a=view(z,arm).reshape(len(X)*M,-1)
        y=Y.astype('f').ravel()
        a-=a.mean(0,dtype='d')
        y-=y.mean()
        gram=a.T@a
        gram.flat[::len(gram)+1]+=.25*gram.trace()/len(gram)
        w['ridge_'+arm]=np.linalg.solve(gram.astype('d'),(a.T@y).astype('d')).astype('f')
    return w,ids
def trace_scores(z,w):
    scores={}
    for arm in ARMS:
        a=view(z,arm)
        scores['parent_'+arm]=(a@w['parent_'+arm])/np.maximum((a*a).sum(2)**.5,1e-7)
        scores['ridge_'+arm]=a@w['ridge_'+arm]
    return scores
def setup():
    st=dict(np.load('learned.npz'))
    groups=load('groups')
    cal=groups['cal']
    masks=load('targets')
    w,ids=fit(gather(cal),labels(cal,masks),st)
    yy,xx=np.mgrid[.005:1:.01,.005:1:.01]
    grid=np.stack([xx,yy],-1).reshape(-1,2)
    fixed=grid[sum(check(target(i,masks),grid).astype(int) for i in cal).argmax()]
    np.savez('readout.npz',**w,fixed=fixed)
    save('selected',{'ids':ids,'point':fixed.tolist(),'hash':hashlib.sha256(Path('readout.npz').read_bytes()).hexdigest()})
    info('frozen',ids,fixed)
def predict():
    st=dict(np.load('learned.npz'));w=dict(np.load('readout.npz'))
    groups=load('groups');rows={}
    for g in ['cal','cars','bikes','reserve']:
        ids=groups[g]
        while not all(Path(f'cache/{i}.npz').exists() for i in ids):time.sleep(3)
        for ii in batches(ids,8):
            X=gather(ii)
            z=normalize(fast(X,st),st)
            scores=trace_scores(z,w)
            for j,i in enumerate(ii):
                with np.load(f'cache/{i}.npz') as d:
                    a=np.concatenate([d[f'p{s}'].ravel() for s in S])
                rows[i]={'fixed':w['fixed'].tolist()+[0,0],'former':point(a)}
                for name,v in scores.items():rows[i][name]=point(v[j])
        info('predictions',g,len(ids))
    save('predictions',rows)
def point(v):
    j=int(v.argmax())
    return XY[j].tolist()+[float(v[j])]
if __name__=='__main__':
    setup();predict()
