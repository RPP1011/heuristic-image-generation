"""Compare full editing with random subspaces matched to the original number of coordinates."""
from edits import *
def check(folder):
    results=[]
    start=time.time()
    for c,d in enumerate([20,22,16,28,24,24]):
        m=read(folder/f'class{c}.npz')
        for k in range(len(m['weight'])):
            rng=t.Generator(device=D).manual_seed(310000+100*c+k)
            root=m['root'][k]
            def sample(nn):
                j=t.multinomial(m['material_prob'][k],nn,replacement=True,generator=rng)
                z=m['mean'][k]+t.randn(nn,72,device=D,generator=rng)@root.T
                z[:,45:48]+=m['effect'][j]
                return z,t.randn(nn,64,64,device=D,generator=rng)
            cal,eps=sample(256)
            scale=features(render(m,cal,eps)).std(0).clamp_min(1e-6)
            z,eps=sample(1)
            cov=root@root.T
            basis=t.block_diag(*[t.linalg.cholesky(cov[s,s]) for s in blocks.values()])
            Q=t.linalg.qr(t.randn(72,d,device=D,generator=rng)).Q
            reduced=basis@Q
            results.append(solve(m,z[0],eps[0],scale,reduced,16,False))
        print(c,time.time()-start,flush=True)
    np.savez_compressed(folder/'capacity.npz',reduced=results)
if __name__=='__main__':check(Path('model'))
