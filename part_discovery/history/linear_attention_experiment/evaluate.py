import numpy as np,sys,json
from scipy.spatial.distance import cdist
from denoise import *
from scipy.ndimage import sobel
from sklearn.svm import SVC

def describe(x):
    # Independent features for comparing whole sets of generated and test images.
    x=x.astype('f');v=x.mean(-1)
    gy,gx=sobel(v,axis=1)/8,sobel(v,axis=2)/8
    mag=np.hypot(gx,gy)
    angle=np.arctan2(gy,gx)
    f=np.stack([mag*np.maximum(np.cos(angle-i*np.pi/4),0)**4 for i in range(8)],axis=-1)
    def pool(x,n):return x.reshape(len(x),n,36//n,n,36//n,-1).mean((2,4)).reshape(len(x),-1)
    return np.concatenate([pool(x,6),pool(f,4)*5],1)

def evaluate(kind):
    data=np.load(kind+'.npz');test=data['test'];m=load(kind);rng=np.random.default_rng(990)
    images=data['x'].astype('f')/255;truth=images[test]
    train=images[~test]
    classes=data['y'];ids=data['ids'][test]
    errors=np.zeros((len(truth),4,3))
    for i,s in enumerate(SIGMAS):
        xt=truth+s*rng.standard_normal(truth.shape,dtype='f')
        for j in range(0,len(xt),24):
            inp=xt[j:j+24]
            blocks=descriptors(inp,s)
            for k,mode in enumerate(MODES):
                v=blocks[0] if k==0 else np.concatenate([blocks[0],blocks[k]],axis=1)
                est=(inp+s*frame(v@m['steps'][i][mode])).clip(0,1)
                errors[j:j+len(inp),i,k]=((est-truth[j:j+len(inp)])**2).mean((1,2,3))
    print('holdout mse',errors.mean(0),flush=True)
    psnr=-10*np.log10(errors)
    unit=np.stack([psnr[ids==i].mean(axis=(0,1)) for i in np.unique(ids)])
    bootstrap=unit[rng.integers(len(unit),size=(5000,len(unit)))].mean(1)
    def ci(a):return np.percentile(a,[2.5,97.5]).tolist()
    report={'ntrain':len(train),'ntest':len(truth),'nheld_sources':len(unit),'psnr_by_level':psnr.mean(0).tolist(),
            'psnr':unit.mean(0).tolist(),'delta_ci_vs_local':ci(bootstrap[:,2]-bootstrap[:,0]),'delta_ci_vs_uniform':ci(bootstrap[:,2]-bootstrap[:,1])}
    print(report,flush=True)
    np.savez(kind+'/heldout.npz',errors=errors,ids=ids)
    f=describe(train);reference=describe(truth)
    clf=SVC(C=10,kernel='rbf',gamma='scale').fit(f,classes[~test])
    report['real_acc']=clf.score(reference,classes[test])
    tau=np.median(cdist(f[:500],f[:500],'sqeuclidean'))
    def rbf(a,b):return np.exp(-cdist(a,b,'sqeuclidean')/(2*tau))
    def pair(k):return (k.sum()-np.trace(k))/(len(k)*(len(k)-1))
    def spread(z):return float(np.mean(np.abs(np.diff(z,axis=2))))
    report['real_detail']=spread(truth)
    report['generation']={}
    y=np.tile(np.arange(len(data['names'])),32 if kind=='photos' else 60)
    for k,mode in enumerate(MODES):
        out=generate(m,y,80650391,mode)
        features=describe(out)
        mmd=pair(rbf(reference,reference))+pair(rbf(features,features))-2*rbf(reference,features).mean()
        scores={'mmd2':float(mmd),'recognition':float(clf.score(features,y)),'detail':spread(out),
        'min_dist_train':float(cdist(features,f).min(1).mean())}
        report['generation'][mode]=scores
        print(mode,scores,flush=True)
        np.savez_compressed(kind+'/'+mode+'.npz',x=np.uint8(np.round(out*255)),y=y)
    Path(kind+'/results.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':evaluate(sys.argv[1])
