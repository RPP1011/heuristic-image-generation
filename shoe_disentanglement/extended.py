"""Exploratory extension. Include the four audit readings as targets; they are no longer held out."""
from evaluate import *
def extended(c,k,m,seed):
 rng=np.random.default_rng(seed)
 d=len(m['matrix'][0])
 z=rng.standard_normal(d)
 noise=rng.standard_normal(5120,dtype='f')
 def q(x):
    return measure(c,k,z+x,np.broadcast_to(noise,(len(x),5120)))/m['scale']
 ref=q(np.zeros((1,d)))
 def delta(x):return q(x)-ref
 n=16
 goal=np.r_[np.eye(n),-np.eye(n)]*.6
 def local(center,step,lam,weight):
    eye=np.eye(d)*step
    A=(q(center+eye)-q(center-eye)).T/(step*2)
    A[:12]=A[:12]*(1-weight)+np.array(m['matrix'])*weight
    return solve(A,np.eye(n),lam)
 B=local(np.zeros(d),.55,.012,.1)
 best=np.zeros((32,d))
 output=np.zeros((32,n))
 cost=np.sum(goal**2,1)
 h=best.copy()
 e=goal.copy()
 for _ in range(8):
    h=limit(h+limit(.85*e@B,1.8),3.)
    v=delta(h)
    e=goal-v
    err=np.sum(e**2,1)
    ix=err<cost
    best[ix]=h[ix];cost[ix]=err[ix];output[ix]=v[ix]
 for i in np.where(cost>.13**2)[0]:
    h=best[i].copy()
    B=local(h,.275,.005,.05)
    e=goal[i]-output[i]
    for _ in range(6):
        h=limit(h+limit(.8*e@B,1.4),3.)
        v=delta(h[None,:])[0]
        e=goal[i]-v
        if e@e<cost[i]:
            cost[i]=e@e;best[i]=h;output[i]=v
 return output
if __name__=='__main__':
 t0=time.monotonic()
 allresults=[]
 for i,(c,k) in enumerate(styles()):
    allresults.append(extended(c,k,maps[f'{c}_{k}'],345921+i))
    if i%12==0:print(i,time.monotonic()-t0,flush=True)
 np.savez_compressed('extended.npz',delta=allresults)
