"""Local editability of the five blocks and of the full 72-dimensional renderer."""
from benchmark import *
import time
# The rows correspond to the 16 final-image measurements in benchmark.features.
allowed=['geometry']*6+['pigment']*3+['material','shading','shading',
                          'geometry','material','pigment','geometry']
def cap(x,r):
    return x*(r/x.norm(dim=-1,keepdim=True).clamp_min(r))

def solve(m,source,noise,scale,basis,n,restricted):
    eye=t.eye(n,device=D)
    goal=t.cat((eye,-eye))*.6
    d=basis.shape[1]
    origin=features(render(m,source[None],noise[None]))[:,:n]
    def query(h):
        shape=h.shape[:-1]
        flat=h.reshape(-1,d)
        out=[]
        for a in flat.split(384):
            x=render(m,source+a@basis.T,noise[None].expand(len(a),-1,-1))
            out.append((features(x)[:,:n]-origin)/scale[:n])
        return t.cat(out).reshape(*shape,n)
    permit=t.ones(len(goal),d,device=D)
    if restricted:
        permit.zero_()
        for i in range(len(goal)):permit[i,blocks[allowed[i%n]]]=1
    def inv(center,step,lam,mask):
        unit=t.eye(d,device=D)*step
        both=t.cat([unit,-unit])
        q=query(center[:,None]+both)
        jac=((q[:,:d]-q[:,d:])/(2*step)).transpose(-2,-1)*mask[:,None]
        return t.linalg.solve(jac@jac.transpose(-2,-1)+lam*eye,jac)
    best=t.zeros(len(goal),d,device=D)
    output=t.zeros_like(goal);cost=goal.square().sum(1)
    for pass_id in range(2):
        ix=t.where(cost>.13**2)[0]
        if not len(ix):break
        # All requests start at the same latent vector, so the initial probes are shared.
        h=best[ix]
        if pass_id: B=inv(h,.275,.005,permit[ix])
        else: B=inv(h[:1],.55,.012,permit[ix])
        e=goal[ix]-output[ix]
        for _ in range(6 if pass_id else 8):
            correction=(e[:,None,:]@B).squeeze(1)
            h=cap(h+cap(correction*(.80 if pass_id else .85),1.4 if pass_id else 1.8),3.)
            pred=query(h)
            e=goal[ix]-pred
            value=e.square().sum(1)
            improved=value<cost[ix]
            rows=ix[improved]
            cost[rows]=value[improved];best[rows]=h[improved];output[rows]=pred[improved]
    if restricted:assert ((best*(1-permit))==0).all()
    return output.cpu().numpy()

def evaluate(folder):
    start=time.time()
    results={k:[] for k in ('block12','free12','block16','free16')}
    keys=[]
    for c in range(6):
        m=read(folder/f'class{c}.npz')
        for k in range(len(m['weight'])):
            rng=t.Generator(device=D).manual_seed(310000+100*c+k)
            root=m['root'][k]
            # Within-style SD estimated from separate calibration draws.
            def sample(nn):
                j=t.multinomial(m['material_prob'][k],nn,replacement=True,generator=rng)
                z=m['mean'][k]+t.randn(nn,72,device=D,generator=rng)@root.T
                z[:,45:48]+=m['effect'][j]
                return z,t.randn(nn,64,64,device=D,generator=rng)
            cal,eps=sample(256)
            scale=features(render(m,cal,eps)).std(0).clamp_min(1e-6)
            z,eps=sample(1)
            # Permit direct block interventions independent of cross-block sampling covariance.
            cov=root@root.T
            basis=t.block_diag(*[t.linalg.cholesky(cov[s,s]) for s in blocks.values()])
            for n in [12,16]:
                for restrict in (True,False):
                    key=('block' if restrict else 'free')+str(n)
                    results[key].append(solve(m,z[0],eps[0],scale,basis,n,restrict))
            keys.append([c,k])
            if len(keys)%20==1:print(len(keys),time.time()-start,flush=True)
    np.savez_compressed(folder/'edits.npz',keys=keys,**results)
if __name__=='__main__':evaluate(Path('model'))
