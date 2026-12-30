from core import *
import time
t0=time.monotonic()
results={}
for i,(c,k) in enumerate(styles()):
    rng=np.random.default_rng(4000+i)
    d=len(params(c,k)[1])
    z=rng.normal(size=(256,d))
    eps=rng.standard_normal(size=(256,5120),dtype='f')
    v=measure(c,k,np.r_[z,-z],np.tile(eps,(2,1)))
    std=v.std(0).clip(1e-7)
    M=np.linalg.lstsq(z,(v[:256]-v[256:])/(2*std),rcond=None)[0].T[:12]
    u,s,vh=np.linalg.svd(M,full_matrices=True)
    # Orthogonal polar factor of standardized responses and its complement
    Q=u@vh[:12]
    R=vh[12:]
    # Match each property to the single PCA axis with the strongest estimated response.
    single=np.eye(d)[abs(M).argmax(1)]*np.sign(M[np.arange(12),abs(M).argmax(1)])[:,None]
    D=np.linalg.pinv(M).T
    assert np.max(abs(M@D.T-np.eye(12)))<1e-9
    assert np.max(abs(M@R.T))<1e-9
    results[f'{c}_{k}']=dict(scale=std.tolist(),matrix=M.tolist(),rotation=Q.tolist(),linear=D.tolist(),pca=single.tolist(),residual=R.tolist(),singular=s.tolist())
    if i%12==0:print(i,round(time.monotonic()-t0,1),s[-1],flush=True)
Path('maps.json').write_text(json.dumps(results,separators=(',',':')))
