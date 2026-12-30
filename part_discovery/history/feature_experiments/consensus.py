"""Align score maps across scales so that multiple views can support a location."""
from hough import *
from scipy.sparse import csr_matrix
@functools.lru_cache(None)
def alignment():
    rows=[];cols=[];weights=[]
    for s,n,start in zip(S,N,np.cumsum([0]+[n*n for n in N])):
        pos=XY[:,:2]*s/3-4
        lo=np.floor(pos).astype(int);frac=pos-lo
        for dx in [0,1]:
            for dy in [0,1]:
                x=lo[:,0]+dx;y=lo[:,1]+dy
                ok=(x>=0)&(x<n)&(y>=0)&(y<n)
                rows.extend(np.flatnonzero(ok));cols.extend(start+y[ok]*n+x[ok])
                weights.extend(((1-abs(frac[:,0]-dx))*(1-abs(frac[:,1]-dy))*.25)[ok])
    return csr_matrix((np.array(weights,'f'),(rows,cols)),shape=(M,M))
def combine(a):
    z=[]
    for m in np.split(a,np.cumsum([n*n for n in N])[:-1],axis=1):
        z.append((m-m.mean(1,keepdims=True))/np.maximum(m.std(1,keepdims=True),1e-7))
    return (alignment()@np.concatenate(z,axis=1).T).T
def run():
    groups=load('groups')
    st=dict(np.load('learned.npz'));w=dict(np.load('readout.npz'));ht=dict(np.load('hough.npz'))
    prediction={}
    for g in ['cal','cars','bikes','reserve']:
        ids=groups[g]
        for ii in batches(ids,10):
            x=gather(ii)
            v=trace_scores(normalize(fast(x,st),st),w)
            v.update(scores(x,ht))
            res={'multi'+k:combine(q) for k,q in v.items()}
            for j,i in enumerate(ii):prediction[i]={k:point(a[j]) for k,a in res.items()}
        info(g)
    save('views',prediction)
if __name__=='__main__':run()
