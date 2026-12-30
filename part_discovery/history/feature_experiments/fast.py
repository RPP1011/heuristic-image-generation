from relations import *
import ctypes as C
def fast(X,st):
    if not Path('votes_native.so').exists():return blocks(X,st)
    n=len(X)
    assert X.shape==(n,M,2) and X.dtype==np.int16
    x=np.ascontiguousarray(X)
    out=np.zeros((7,n,M,56),'f')
    lib=C.CDLL('./votes_native.so')
    call=lib.pool_votes;call.argtypes=[C.c_int]*7+[C.c_void_p]*5;call.restype=None
    for l in range(2):
        v,t,b=[st[k+str(l)] for k in ['v','t','bag']]
        assert all(a.dtype=='f' and a.flags.c_contiguous for a in [v,t,b])
        assert x[:,:,l].min()>=0 and x[:,:,l].max()<len(v)
        assert v.shape==[(992,24),(2000,32)][l] and t.shape==(24,*v.shape) and b.shape==(3,*v.shape)
        for h,start in zip(N,np.cumsum([0]+[j*j for j in N])):
            call(n,M,*v.shape,l,h,int(start),*[a.ctypes.data for a in (x,v,t,b,out)])
    return list(out)
if __name__=='__main__':
    X=gather(load('groups')['discover'][:6])
    st=dict(np.load('offsets.npz'))
    a=fast(X,st);info('fast')
    b=blocks(X,st);info('numpy')
    for y,z in zip(a,b):np.testing.assert_allclose(y,z,atol=1e-6)
    print('verified all seven blocks')
