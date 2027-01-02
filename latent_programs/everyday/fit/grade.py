"""Model-free recognition: which held-out real shapes is a noun nearest to? Point distance only."""
import sys,json; import os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import where
import numpy as np,h5py; from collections import Counter; from multiprocessing import Pool; from scipy.spatial import cKDTree
from noun_fit import build,skin,D
N=['airplane','bag','cap','car','chair','earphone','guitar','knife','lamp','laptop','motorcycle','cup','pistol','rocket','skateboard','table']
f=h5py.File(D+'test0.h5'); L=f['label'][:].ravel(); X=f['data'][:].astype(float); g=np.random.default_rng(0)
I=np.concatenate([g.permutation(np.flatnonzero(L==c))[:25] for c in range(16)])            # up to 25 unseen shapes per class
def norm(x,n=700):
    x=x[np.random.default_rng(1).permutation(len(x))[:n]]; x=x-(x.min(0)+x.max(0))/2; return x/np.linalg.norm(x,axis=1).max()
R=[norm(X[i]) for i in I]; T=[cKDTree(r) for r in R]; C=L[I]
def near(x,skip=-1):
    x=norm(x); t=cKDTree(x); d=np.array([np.inf if j==skip else (T[j].query(x)[0].mean()+t.query(R[j])[0].mean())/2 for j in range(len(R))]); return d
def vote(d,k=5):
    o=np.argsort(d)[:k]; return Counter(N[C[i]] for i in o)
def real(j): return C[j],vote(near(X[I[j]],j)).most_common(1)[0][0]
if __name__=='__main__':
    print('reference shapes per class',dict(Counter(N[c] for c in C)))
    with Pool(4) as q: r=q.map(real,range(len(I)))
    acc={n:np.mean([a==n for c,a in r if N[c]==n]) for n in N if any(N[c]==n for c,_ in r)}; print('ceiling: real unseen shapes named correctly',round(np.mean(list(acc.values())),3),{k:round(float(v),2) for k,v in acc.items()})
    E=json.load(open(where.FIT+'/entries.json')); ok=0
    for n,e in E.items():
        s=np.array(e['size']); d=near(np.vstack([skin(q) for _,q in build(e,-s/2,s/2)])); v=vote(d); ok+=v.most_common(1)[0][0]==n; print('fitted',n.ljust(11),dict(v))
    print('fitted named correctly',ok,'of',len(E))
    from world import scene,local
    for n in ('chair','table','lamp','car'):
        best=None
        for turn in range(4):                                             # my frame differs from the data's, so try the four headings
            P=np.vstack([skin([np.asarray(q) for q in p[1:]],.03*80) for p in local(scene('a '+n)[0])]); a=turn*np.pi/2; P=P@np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); d=near(P)
            if best is None or np.sort(d)[:5].mean()<best[0]: best=(np.sort(d)[:5].mean(),vote(d))
        print('hand-built',n.ljust(11),dict(best[1]))
