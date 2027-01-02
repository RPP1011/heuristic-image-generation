"""Labeled 3D points -> noun entry. Medians, quantiles and nearest neighbors only: no network, no pretrained weights, no hand-set shape."""
import os,sys; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import where
import json,sys,numpy as np,h5py
from collections import Counter
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment
D=where.DATA+'/shapenetpart/'; K=9; MOST=6
CLASS=dict(airplane=(0,['body','wing','tail','engine']),car=(3,['roof','hood','wheel','body']),chair=(4,['back','seat','leg','arm']),knife=(7,['blade','handle']),lamp=(8,None),laptop=(9,['base','screen']),motorcycle=(10,None),cup=(11,['handle','body']),skateboard=(14,['wheel','deck','belt']),table=(15,['top','leg','drawer']))
FIRST={0:0,3:8,4:12,7:22,8:24,9:28,10:30,11:36,14:44,15:47}
def load(split,c):
    f=h5py.File(D+split+'0.h5'); q=f['label'][:].ravel()==c; return f['data'][:][q].astype(float),f['seg'][:][q]
def pieces(x,s,eps=.085,least=14):
    """Physical pieces of every labeled part."""
    out=[]
    for p in np.unique(s):
        y=x[s==p]
        if len(y)<least: continue
        n,l=connected_components(cKDTree(y).sparse_distance_matrix(cKDTree(y),eps),directed=False); c=np.bincount(l); big=np.flatnonzero(c>=least)
        if not len(big): continue
        near=cKDTree(y[np.isin(l,big)]).query(y)[1]; l=l[np.isin(l,big)][near]
        out+=[(int(p),y[l==b]) for b in big]
    return out
def stations(y,a):
    """Where the piece starts and stops, across two directions, at K places along axis a. Everything in the piece's own 0-1 box."""
    lo,hi=y.min(0),y.max(0); u=(y-lo)/np.maximum(hi-lo,1e-6); o=[i for i in range(3) if i!=a]; t=np.linspace(0,1,K); r=np.zeros((K,4))
    for k in range(K):
        d=np.abs(u[:,a]-t[k]); i=np.argsort(d)[:max(8,min(len(y)//12,(d<.07).sum()))]; q=np.quantile(u[i][:,o],[.04,.96],axis=0); r[k]=[q[0,0],q[1,0],q[0,1],q[1,1]]
    return r
def oval(n,e):
    a=(np.arange(n)+.5)*2*np.pi/n; c,s=np.cos(a),np.sin(a); return np.c_[np.sign(c)*np.abs(c)**(2/e),np.sign(s)*np.abs(s)**(2/e)]
def rings(prof,t,a,lo,hi,section,n=20):
    """Stations back to 3D cross-sections."""
    o=[i for i in range(3) if i!=a]; c=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],float) if section=='square' else oval(n,2 if section=='round' else 5); R=[]
    for q,h in zip(prof,t):
        P=np.zeros((len(c),3)); P[:,a]=h; P[:,o[0]]=(q[0]+q[1])/2+c[:,0]*(q[1]-q[0])/2; P[:,o[1]]=(q[2]+q[3])/2+c[:,1]*(q[3]-q[2])/2; R.append(lo+P*(hi-lo))
    return R
def skin(R,step=.035):
    """Points on the surface of a stack of cross-sections."""
    out=[]
    for A,B in zip(R,R[1:]):
        k=len(A); q=np.stack([A,np.roll(A,-1,0),np.roll(B,-1,0),B],1); w=max(1,int(np.ceil(np.linalg.norm(q[:,1]-q[:,0],axis=1).max()/step))); h=max(1,int(np.ceil(np.linalg.norm(q[:,3]-q[:,0],axis=1).max()/step))); u,v=[g.ravel()[:,None,None] for g in np.meshgrid((np.arange(w)+.5)/w,(np.arange(h)+.5)/h)]
        out.append(((1-v)*((1-u)*q[None,:,0]+u*q[None,:,1])+v*((1-u)*q[None,:,3]+u*q[None,:,2])).reshape(-1,3))
    for C in (R[0],R[-1]):
        m=C.mean(0); r=np.linalg.norm(C-m,axis=1).max(); n=max(1,int(r/step)); out+=[m+(C-m)*s for s in (np.arange(n)+.5)/n]
    return np.vstack(out)
def chamfer(a,b): return (cKDTree(b).query(a)[0].mean()+cKDTree(a).query(b)[0].mean())/2
def thin(prof,t,tol=.05):
    """Fewest stations that keep every edge within tol, at most MOST."""
    keep=[0,len(t)-1]
    while len(keep)<MOST:
        e=[np.abs(prof[i]-[np.interp(t[i],t[keep],prof[keep,j]) for j in range(4)]).max() for i in range(len(t))]; i=int(np.argmax(e))
        if e[i]<tol: break
        keep=sorted({*keep,i})
    return prof[keep],t[keep]
SECTION=('square','round','soft')
def one(y,a,sec): return chamfer(skin(rings(stations(y,a),np.linspace(0,1,K),a,y.min(0),y.max(0),sec)),y)
def best(ys):
    """One sweep direction and section for the same piece in many shapes."""
    return min((np.mean([one(y,a,c) for y in ys]),a,c) for a in range(3) for c in SECTION)
def cells(ys,gain=.88,depth=2):
    """Cut a piece in two, at the same place in every shape, only when that clearly fits better."""
    whole=best(ys)
    if depth and min(map(len,ys))>120:
        tries=[]
        for a in range(3):
            for c in (.33,.5,.67):
                lo=[y[(y[:,a]-y[:,a].min())/np.ptp(y[:,a])<=c] for y in ys]; hi=[y[(y[:,a]-y[:,a].min())/np.ptp(y[:,a])>c] for y in ys]
                if min(map(len,lo+hi))<30: continue
                n=[len(l)/len(y) for l,y in zip(lo,ys)]; p,q=best(lo[:10]),best(hi[:10]); tries.append((np.mean(n)*p[0]+(1-np.mean(n))*q[0],a,c,lo,hi))
        if tries:
            t=min(tries,key=lambda t:t[0])
            if t[0]<gain*whole[0]: return [([(t[1],t[2],0)]+path,ax,sec) for path,ax,sec in cells(t[3],gain,depth-1)]+[([(t[1],t[2],1)]+path,ax,sec) for path,ax,sec in cells(t[4],gain,depth-1)]
    return [([],whole[1],whole[2])]
def cut(y,path):
    for a,c,side in path:
        u=(y[:,a]-y[:,a].min())/max(np.ptp(y[:,a]),1e-6); z=y[(u>c) if side else (u<=c)]; y=z if len(z)>=8 else y
    return y
def mirror(X):
    """The left-right direction, if the class has one: the flip that changes its shapes least."""
    e={a:np.median([cKDTree(x).query(np.where(np.arange(3)==a,x.min(0)+x.max(0)-x,x))[0].mean() for x in X[:60]]) for a in (0,2)}; a=min(e,key=e.get); return (a if e[a]<.045 else None),e
def fit(name,near=15):
    c,_=CLASS[name]; X,S=load('train',c); m,e=mirror(X)
    if m is not None: X=np.array([np.r_[x,np.where(np.arange(3)==m,x.min(0)+x.max(0)-x,x)] for x in X]); S=np.c_[S,S]
    P=[pieces(x,s) for x,s in zip(X,S)]; sig=[tuple(sorted(Counter(p for p,_ in q).items())) for q in P]; count=Counter(sig); seen=Counter(p for q in P for p in {a for a,_ in q}); must={p for p,n in seen.items() if n>.5*len(P)}
    mode=next((s for s,_ in count.most_common() if must<={p for p,_ in s}),count.most_common(1)[0][0]); I=[i for i,s in enumerate(sig) if s==mode]; slots=[(p,k) for p,n in mode for k in range(n)]
    box=[(x.min(0),x.max(0)) for x in X]; U=lambda i,y:(y-box[i][0])/(box[i][1]-box[i][0]); cen={i:{p:[(U(i,y).min(0)+U(i,y).max(0))/2 for q,y in P[i] if q==p] for p,_ in mode} for i in I}; tmpl={p:np.array(cen[I[0]][p]) for p,_ in mode}; order={}
    for _ in range(6):                                                    # same piece, same slot, in every example
        for i in I: order[i]={p:linear_sum_assignment(np.linalg.norm(tmpl[p][:,None]-np.array(cen[i][p])[None],axis=2))[1] for p,_ in mode}
        tmpl={p:np.median([np.array(cen[i][p])[order[i][p]] for i in I],0) for p,_ in mode}
    get=lambda i,p,k:[y for q,y in P[i] if q==p][order[i][p][k]]
    flip={(p,k):np.array([a!=1 and n>1 and tmpl[p][k][a]<.44 for a in range(3)]) for p,n in mode for k in range(n)}   # repeated parts are one part, mirrored
    look=lambda i,p,k:np.where(flip[p,k],box[i][0]+box[i][1]-get(i,p,k),get(i,p,k))
    B=np.array([np.r_[np.concatenate([np.r_[U(i,get(i,p,k)).min(0),U(i,get(i,p,k)).max(0)] for p,k in slots]),(box[i][1]-box[i][0])/2] for i in I]); F=np.array([np.concatenate([stations(look(i,p,0),a).ravel() for p,_ in mode for a in range(3)])/np.sqrt(4*K) for i in I])
    V=np.c_[B,F]; d=np.linalg.norm(V[:,None]-V[None],axis=2); near=min(near,len(I)); core=int(np.argmin(np.sort(d,1)[:,near-1])); J=[I[j] for j in np.argsort(d[core])[:near]]; med=np.median(B[np.argsort(d[core])[:near]],0); lo,hi=(med[:-3].reshape(-1,2,3)[:,z].copy() for z in (0,1)); size=med[-3:]*2
    joins=[]                                                              # pieces that touch in most examples must touch in the entry
    for s in range(len(slots)):
        for t in range(s+1,len(slots)):
            if np.mean([cKDTree(get(i,*slots[s])).query(get(i,*slots[t]))[0].min()<.07 for i in J])>.5:
                joins.append((s,t))
                for a in range(3):
                    u,v=(s,t) if lo[s][a]<lo[t][a] else (t,s); g=lo[v][a]-hi[u][a]
                    if 0<g<.06 and slots[s][0]!=slots[t][0]: thinner=u if (hi[u]-lo[u]).prod()<(hi[v]-lo[v]).prod() else v; (hi if thinner==u else lo)[thinner][a]+=g*1.05 if thinner==u else -g*1.05
    parts=[]
    for p,n in mode:
        rest=[i for i in I if i not in J][:16] or J; ys=[look(i,p,k) for i in J for k in range(n)]; out=[look(i,p,k) for i in rest for k in range(min(n,2))]
        def shared(plan):
            M=[]
            for path,a,sec in plan:
                z=[(y,cut(y,path)) for y in ys]; rel=np.median([np.r_[(c.min(0)-y.min(0))/np.maximum(np.ptp(y,axis=0),1e-6),(c.max(0)-y.min(0))/np.maximum(np.ptp(y,axis=0),1e-6)] for y,c in z],0); prof=np.median([stations(c,a) for _,c in z],0); w=np.maximum(prof.max(0)[[1,3]]-prof.min(0)[[0,2]],1e-6); o=prof.min(0)[[0,2]]; prof=(prof-o[[0,0,1,1]])/w[[0,0,1,1]]; prof,t=thin(prof,np.linspace(0,1,K),.07)
                for a2 in path:                                           # cut faces stay closed
                    if a2[2]: rel[a2[0]]=min(rel[a2[0]],a2[1])
                M.append((a,sec,rel,prof,t))
            return M
        def miss(M):
            e=[]
            for y in out:
                l,w=y.min(0),np.ptp(y,axis=0); q=np.vstack([skin(rings(Q,T,a,l+R[:3]*w,l+R[3:]*w,c)) for a,c,R,Q,T in M]); e.append(chamfer(q,y))
            return np.mean(e)
        whole=min((shared([([],a,c)]) for a in range(3) for c in SECTION),key=miss); split=shared(cells(ys[:24])); M=split if miss(split)<.85*miss(whole) else whole     # a split must pay off on shapes outside the average
        for a,sec,rel,prof,t in M:
            for k in range(n):
                s=slots.index((p,k)); L,H=rel[:3].copy(),rel[3:].copy(); T,Q=t.copy(),prof.copy(); cross=[i for i in range(3) if i!=a]
                for ax in np.flatnonzero(flip[p,k]):
                    L[ax],H[ax]=1-H[ax],1-L[ax]
                    if ax==a: T,Q=1-T[::-1],Q[::-1]
                    else: j=2*cross.index(ax); Q=Q.copy(); Q[:,[j,j+1]]=1-Q[:,[j+1,j]]
                parts.append(dict(part=p-FIRST[c],piece=k,axis='xyz'[a],section=sec,lo=(lo[s]+L*(hi[s]-lo[s])).round(3).tolist(),hi=(lo[s]+H*(hi[s]-lo[s])).round(3).tolist(),stations=np.c_[T,Q].round(2).tolist()))
    values=sum(6*n+sum(5*len(q['stations']) for q in parts if q['part']==p-FIRST[c] and q['piece']==0) for p,n in mode); ext=np.array([b-a for a,b in box]); q=np.quantile(ext/ext.max(1,keepdims=True),[.1,.5,.9],0)
    return dict(noun=name,examples=len(X),mirror=None if m is None else 'xyz'[m],structure=[(p-FIRST[c],n) for p,n in mode],share=round(len(I)/len(X),3),averaged=near,values=values,size=size.round(3).tolist(),proportions=q.round(3).tolist(),optional={int(p-FIRST[c]):round(n/len(P),2) for p,n in seen.items()},joins=len(joins),parts=parts)
def build(E,lo,hi):
    lo,hi=np.array(lo,float),np.array(hi,float); out=[]
    for p in E['parts']:
        q=np.array(p['stations']); a='xyz'.index(p['axis']); b,c=(lo+np.array(p[k])*(hi-lo) for k in ('lo','hi')); out.append((p['part'],rings(q[:,1:],q[:,0],a,b,c,p['section'])))
    return out
def check(E):
    """Unseen shapes. Only the bounding box of each is supplied."""
    c=CLASS[E['noun']][0]; X,_=load('test',c); T,_=load('train',c); g=np.random.default_rng(0); r=[]
    for x in X[:60]:
        lo,hi=x.min(0),x.max(0); y=np.vstack([skin(R) for _,R in build(E,lo,hi)]); y=y[g.permutation(len(y))[:2048]]; J=g.permutation(len(T))[:12]; N=[(t-t.min(0))/(t.max(0)-t.min(0))*(hi-lo)+lo for t in T[J]]; B=rings(np.array([[0,1,0,1]]*2,float),[0,1],1,lo,hi,'square'); b=skin(B); r.append([chamfer(y,x),chamfer(b[g.permutation(len(b))[:2048]],x),np.mean([chamfer(n,x) for n in N])])
    return np.mean(r,0),len(r)
def run(n):
    E=fit(n); return n,E,check(E)
if __name__=='__main__':
    out={}
    with Pool(4) as q:
        for n,E,(e,m) in q.imap(run,CLASS):
            out[n]=E; print(f"{n:11} shapes {E['examples']:4} structure {E['structure']} held by {E['share']:.0%}, averaged {E['averaged']}, sweeps {len(E['parts'])}, values {E['values']}, mirror {E['mirror']} | unseen n={m} error: fitted {e[0]:.4f}  one box {e[1]:.4f}  another real example {e[2]:.4f}",flush=True)
    json.dump(out,open(where.FIT+'/entries.json','w'))
