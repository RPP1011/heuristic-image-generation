"""Exploratory context check. Freeze the selected IDs, learn broader-view subtypes without masks."""
from round5.synthesize import *
from round5.shared import manifest
def subtypes(z):
    down=z.reshape(len(z),16,5,16,5).mean((2,4)).reshape(len(z),-1)
    x=down/np.maximum(np.linalg.norm(down,axis=1,keepdims=True),1e-7)
    rng=np.random.default_rng(649)
    best=-np.inf
    for _ in range(40):
        c=x[rng.choice(len(x),3,replace=False)]
        for j in range(15):
            sim=x@c.T
            g=sim.argmax(1)
            count=np.bincount(g,minlength=3)
            if count.min()==0:break
            c=np.stack([x[g==k].mean(0) for k in range(3)])
            c/=np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-7)
        if count.min()<20:continue
        if sim.max(1).sum()>best:best=sim.max(1).sum();out=g
    return out
def gen(w,n,seed):
    rng=np.random.default_rng(seed)
    v=w[0]+.65*rng.standard_normal((n,6))@w[1:]
    z=idctn(v.reshape(n,44,44),s=(80,80),axes=(1,2),norm='ortho')
    return np.clip(np.rint(126+54*z),0,255).astype('uint8')
def run():
    a,b=data('train');pool=manifest()['train']
    ranking=json.loads((root/'ranking.json').read_text())
    for k in arms:
        key=ranking[k][0]
        d=np.load(root/k/'train.npz')
        c=np.flatnonzero(d['ids']==key)
        ix=c[np.argsort(-d['scores'][c],kind='stable')]
        sel=ix[np.sort(np.unique(b[ix,0],return_index=True)[1])[:128]]
        assert len(sel)>=90
        _,tr=align(a[sel].astype('f'))
        frames=[]
        for (j,x,y,s),(side,dy,dx) in zip(b[sel],tr):
            u=cv2.imread('photos/'+str(pool[j])+'.jpg',cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
            f=s/side
            mat=np.array([[f,0,x-.5+(dx-39.5)*f],[0,f,y-.5+(dy-39.5)*f]],'f')
            frames.append(cv2.warpAffine(u,mat,(80,80),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101))
        z=standard(np.stack(frames))
        np.save(root/'work'/(k+'_raw.npy'),np.stack(frames))
        g=subtypes(z)
        members=[];weights=[];draws=[]
        for n,label in enumerate(np.argsort(-np.bincount(g))):
            v=z[g==label]
            x=dctn(v,axes=(1,2),norm='ortho')[:,:44,:44].reshape(len(v),-1)
            m=x.mean(0);x-=m
            _,rot=np.linalg.eigh((x@x.T).astype('d'))
            axes=(rot[:,-6:][:,::-1].T@x)/np.sqrt(len(v)-1)
            w=np.vstack([m,axes]).astype('f')
            draws.append(gen(w,16,9700+n));weights.append(w)
            members.append(np.pad(sel[g==label],(0,128-len(v)),constant_values=-1))
        np.savez_compressed(root/k/'wide.npz',draws=draws,weights=weights,members=members)
        print(k,key,[int((s>=0).sum()) for s in members],flush=True)
if __name__=='__main__':run()
