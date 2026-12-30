"""Fit a shared generative family over larger regions defined by pairs of parts."""
from round6.shared import *
from scipy.fft import dctn,idctn
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
W=176;H=112;Y,X=np.indices((H,W),dtype='f')
grid=np.stack([X,Y],-1)
def norm(z):
    y=z.astype('f').reshape(len(z),-1)
    y=y-y.mean(1,keepdims=True)
    return y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-5)
def preprocess(x):
    a=x.astype('f');return ((a-a.mean())/max(a.std(),20)*51+126).clip(0,255).astype('f')
def crop(u,p):
    return preprocess(render_pair(u,p,W)[(W-H)//2:(W+H)//2])
def pairs(split):
    f=np.load(R/'recurrence.npz')
    out={'recur':[f[split][:40]],'appearance':[f[split+'_appearance'][:40]]}
    for method in ['relations','reciprocal']:
        if not (R/method/'pairs.npz').exists():continue
        out[method]=[]
        for a in np.load(R/method/'pairs.npz')[split]:
            sel=a[a[:,0]>=0]
            out[method].append(coordinates(split,sel) if sel.shape[1]==2 else sel)
    return out
def desc(a):
    # Compare coarse spatial arrangements of relative tone and edge variation.
    small=a.reshape(len(a),14,8,22,8)
    light=small.mean((2,4))
    texture=small.std((2,4))
    contrast=light-gaussian_filter(light,(0,2,2))
    return np.hstack([.55*norm(light),.60*norm(contrast),.60*norm(texture)])
def choose(a,keep=16):
    x=desc(a);fx=desc(a[:,:,::-1])
    s=x@x.T;t=x@fx.T
    sim=np.maximum(s,t)
    q=min(keep,len(a))
    merit=np.sort(sim,axis=1)[:,-q:].mean(1)
    ref=merit.argmax()
    flip=t[ref]>s[ref]
    ids=np.argsort(-sim[ref])[:q]
    return ids,flip[ids],merit[ref]
def warp(v,f):
    return cv2.remap(v,grid+f,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
def align(a):
    # Estimate smooth correspondences to the current average using optical flow.
    ref=np.mean(a,axis=0)
    for _ in range(2):
        flows=[]
        for b in a:
            f=cv2.calcOpticalFlowFarneback(ref,b,None,.5,3,21,5,7,1.5,0)
            flows.append(gaussian_filter(f,(3,3,0)))
        f=np.stack(flows)
        f-=f.mean(0)
        f=9*np.tanh(f/9)
        aligned=np.stack([warp(v,d) for v,d in zip(a,f)])
        ref=aligned.mean(0)
    return aligned,f
def fit(a):
    z,f=align(a)
    u=dctn(z,axes=(1,2),norm='ortho')[:,:68,:104].reshape(len(z),-1)
    v=dctn(f,axes=(1,2),norm='ortho')[:,:14,:22].reshape(len(z),-1)
    mat=np.column_stack([u,6*v]).astype('d')
    mean=mat.mean(0)
    x=mat-mean
    _,rot=np.linalg.eigh(x@x.T)
    step=rot[:,-6:][:,::-1].T@x/np.sqrt(len(x)-1)
    return np.vstack([mean,step]).astype('f')
def sample(w,seed,n=16,scale=.55):
    v=w[0]+scale*np.random.default_rng(seed).normal(size=(n,6))@w[1:]
    img=idctn(v[:,:68*104].reshape(n,68,104),s=(H,W),axes=(1,2),norm='ortho')
    flow=idctn(v[:,68*104:].reshape(n,14,22,2),s=(H,W),axes=(1,2),norm='ortho')/6
    return np.stack([warp(a.astype('f'),-f.astype('f')) for a,f in zip(img,flow)]).round().clip(0,255).astype('uint8')
def fit_parent(key,p,seed):
    assert len(np.unique(p[:,0]))==len(p)
    views=np.stack([crop(photo('train',int(q[0])),q) for q in p])
    j,flip,quality=choose(views)
    x=views[j].copy();x[flip]=x[flip,:,::-1]
    state=fit(x);images=sample(state,seed)
    # Random orientation control on exactly the selected training photos and separations.
    rng=np.random.default_rng(seed+123)
    scrambled=p[j].astype('d')
    offset=scrambled[:,4:6]-scrambled[:,1:3]
    t=rng.uniform(-np.pi,np.pi,len(j))
    scrambled[:,4:6]=scrambled[:,1:3]+np.linalg.norm(offset,axis=1,keepdims=True)*np.stack([np.cos(t),np.sin(t)],1)
    random=np.stack([crop(photo('train',int(q[0])),q) for q in scrambled])
    ctrl=fit(random)
    labels={'method':key,'seed':seed,'photos':len(j),'support':len(p),'coherence':float(quality),'flipped':int(flip.sum())}
    k=norm(images);d=k@norm(np.vstack([views,views[:,:,::-1]])).T
    labels.update(nearest_correlation=float(d.max(1).mean()),max_correlation=float(d.max()),draw_correlation=float((k@k.T)[np.triu_indices(16,1)].mean()))
    np.savez_compressed(R/'models'/(key+'.npz'),fit=state,control=ctrl,images=images,random=sample(ctrl,seed),selected=p[j],flipped=flip,seed=seed)
    return labels
def main():
    (R/'models').mkdir(exist_ok=True)
    sets=pairs('train')
    results={}
    for branch,modes in sets.items():
        for m,p in enumerate(modes):
            if len(p)<16:continue
            key=branch+str(m)
            results[key]=fit_parent(key,p,6821+m)
            print(key,results[key],flush=True)
    (R/'fits.json').write_text(json.dumps(results,indent=1))
if __name__=='__main__':main()
