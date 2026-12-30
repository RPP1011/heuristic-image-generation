"""Exploratory two-way split using the patch interior only, ignoring context labels."""
from round7.data import training
from round7.context import *
def cluster(z):
    g=z.reshape(len(z),8,3,8,3).mean((2,4)).reshape(len(z),-1)
    rng=np.random.default_rng(721)
    best=np.inf
    for _ in range(50):
        c=g[rng.choice(len(g),2,replace=False)]
        for t in range(20):
            dist=((g[:,None]-c)**2).sum(2)
            y=dist.argmin(1)
            if np.bincount(y,minlength=2).min()<5:break
            c=np.array([g[y==j].mean(0) for j in (0,1)])
        else:
            err=dist.min(1).sum()
            if err<best:
                best=err
                group=y
    return group
def main():
    a,_,_,_=training();a=resized(a)
    z=feat(a)
    state={}
    split=np.random.default_rng(70319).permutation(len(a))
    for key,ix in zip(['all','half1','half2'],[np.arange(len(a)),*np.array_split(split,2)]):
        group=cluster(z[ix])
        proto=np.stack([z[ix][group==j].mean(0) for j in [0,1]])
        if key!='all' and np.vdot(proto[1]-proto[0],state['all'][1]-state['all'][0])<0:proto=proto[::-1]
        state[key]=proto
        print(key,np.bincount(group))
    d=[v[1]-v[0] for v in state.values()]
    state['consistency']=np.corrcoef(d)[1,2]
    print('split agreement',state['consistency'])
    np.savez_compressed(D/'interior.npz',**state)
    pic=np.vstack([np.hstack([p.reshape(24,24) for p in v]) for v in list(state.values())[:3]])
    cv2.imwrite('round7/interior.png',cv2.resize((126+pic*54).clip(0,255).astype('uint8'),(240,360)))
if __name__=='__main__':main()
