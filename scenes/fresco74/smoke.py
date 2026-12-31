"""Check the gradient solver and each renderer before benchmarking."""
from alloy import *
from fresco import Fresco,METHODS,compile_strokes,grade
from paint import render
from plan import read,sha
from stream import encode
def smoke():
    rng=np.random.default_rng(935)
    x,y=rng.uniform(0,255,(2,N,N,3)).astype('f')
    for f in [0.,.5,1.]:
        h=x*f+y*(1-f)
        assert np.max(abs(h-integrate(x,y,np.full((N,N),f,'f'),h)))<.02
    assert np.max(abs(x-integrate(x,x,rng.random((N,N)).astype('f'),x)))<.02
    x=np.zeros((1024,1024,3),np.uint8)
    x[:,512:]=235
    a,b,c=[compile_strokes(grade(x),931,m) for m in ('round','fresco','detail')]
    assert b==c[:4]
    for left,right in zip(a,b):
        u,v=map(np.array,(left,right))
        assert np.array_equal(u[:,[0,1,4,5,6,7]],v[:,[0,1,4,5,6,7]])
        assert np.all(u[:,2]==u[:,3])
    fine=np.array(c[-1])
    assert np.median(abs(fine[:,4]-90))<12
    assert np.array_equal(render(c,4),render(b))
    assert not np.array_equal(render(a),render(b))
    for m in METHODS:
        engine=Fresco(m)
        for i in (0,27):
            v=read('natural')[i];p=engine.plan(v['text'],v['seeds'][0])
            b=encode(engine.render(p))
            assert b[16:24]==(1024).to_bytes(4,'big')*2
            print(i,m,sha(b),p.get('framing',{}).get('candidate'),flush=True)
    print('SMOKE')
if __name__=='__main__':smoke()
