"""Check the gradient solver and each renderer before benchmarking."""
from alloy import *
from plan import read,sha
from stream import encode
def smoke():
    rng=np.random.default_rng(935)
    x,y=rng.uniform(0,255,(2,N,N,3)).astype('f')
    for f in [0.,.5,1.]:
        h=x*f+y*(1-f)
        assert np.max(abs(h-integrate(x,y,np.full((N,N),f,'f'),h)))<.02
    assert np.max(abs(x-integrate(x,x,rng.random((N,N)).astype('f'),x)))<.02
    for m in METHODS:
        engine=Alloy(m)
        for i in (0,27):
            v=read('natural')[i];p=engine.plan(v['text'],v['seeds'][0])
            b=encode(engine.render(p))
            assert b[16:24]==(1024).to_bytes(4,'big')*2
            print(i,m,sha(b),p.get('framing',{}).get('candidate'),flush=True)
    print('SMOKE')
if __name__=='__main__':smoke()
