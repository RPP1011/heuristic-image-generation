"""Hold out new noises and latent vectors, including the extremes of each selected edit."""
from core import *
import time
maps=json.loads(Path('maps.json').read_text())
methods=['pca','rotation','linear','adaptive']
def limit(x,r):
 return x*np.minimum(1,r/np.maximum(1e-9,np.linalg.norm(x,axis=-1,keepdims=True)))
def solve(A,y,lam=.012):
 return np.linalg.solve(A@A.T+lam*np.eye(len(A)),y.T).T@A

def run(c,k,m,seed,amp=.6,steps=8,refresh=False):
 rng=np.random.default_rng(seed)
 M=np.array(m['matrix'])
 scales=np.array(m['scale'])
 n,d=M.shape
 z=rng.standard_normal(d)
 noise=rng.standard_normal(5120,dtype='f')
 def q(x):
    return measure(c,k,z+x,np.broadcast_to(noise,(len(x),5120)))/scales
 ref=q(np.zeros((1,d)))
 def delta(x): return q(x)-ref
 target=np.r_[np.eye(n),-np.eye(n)]*amp
 changes=[];moves=[]
 for key in methods[:3]:
    U=np.array(m[key])
    a=np.diag(M@U.T)
    h=limit((target/a)@U,3.)
    changes.append(delta(h))
    moves.append(np.linalg.norm(h,axis=1))
 # A local finite-difference map, with mild shrinkage to the global style map.
 eye=np.eye(d)*.55
 y=q(np.r_[eye,-eye])
 A=.9*((y[:d,:n]-y[d:,:n])/1.1).T+.1*M
 B=solve(A,np.eye(n))
 h=np.zeros((len(target),d))
 e=target.copy()
 best=h.copy()
 cost=(e*e).sum(1)
 best_val=np.zeros((len(target),16))
 for j in range(steps):
    h=limit(h+limit(.85*e@B,1.8),3.)
    val=delta(h)
    e=target-val[:,:n]
    v=(e*e).sum(1)
    idx=v<cost
    best[idx]=h[idx];cost[idx]=v[idx];best_val[idx]=val[idx]
 changes.append(best_val.copy());moves.append(np.linalg.norm(best,axis=1))
 if refresh:
    # Spend one more Jacobian on high error cases. Keep the lowest SSE point.
    ids=np.where(np.sqrt(cost)>.13)[0]
    for ix in ids:
        point=best[ix].copy()
        pivots=np.r_[eye,-eye]*.50
        yy=q(point+pivots)
        J=.95*((yy[:d,:n]-yy[d:,:n])/.55).T+.05*M
        B=solve(J,np.eye(n),.005)
        h=point.copy(); error=target[ix]-best_val[ix,:n]
        for _ in range(6):
            h=limit(h+limit(.8*error@B,1.4),3.)
            val=delta(h[None,:])[0]
            error=target[ix]-val[:n]
            v=error@error
            if v<cost[ix]:
                best[ix]=h;cost[ix]=v;best_val[ix]=val
    changes.append(best_val.copy());moves.append(np.linalg.norm(best,axis=1))
 # Test the residual subspace separately. Unit steps along all unnamed directions.
 residual=delta(np.array(m['residual']))
 return np.stack(changes),np.stack(moves),residual

if __name__=='__main__':
 t0=time.monotonic()
 data=[];move=[];residual=[];keys=[]
 for i,(c,k) in enumerate(styles()):
    m=maps[f'{c}_{k}']
    for j in range(6):
        a,b,r=run(c,k,m,987000+10*i+j)
        data.append(a);move.append(b);residual.extend(r);keys.append([c,k,j])
    if i%12==0:
        print(i,round(time.monotonic()-t0,2),flush=True)
        np.savez('partial.npz',delta=data,moves=move,residual=residual,keys=keys)
 np.savez_compressed('results.npz',delta=data,moves=move,residual=residual,keys=keys)
