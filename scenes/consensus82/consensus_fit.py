"""Fit an image-disjoint class recognizability prior without an external evaluator."""
from parts import Bank
from plan import save
from alloy import raw,paths
import numpy as np,cv2 as cv

def describe(photo,mask,ratio):
    # Render into a fixed frame at the unwarped aspect ratio.
    w=int(max(5,round(60*min(1.,ratio))))
    h=int(max(5,round(60*min(1.,1/ratio))))
    x=(64-w)//2;y=(64-h)//2
    alpha=np.zeros((64,64),'f')
    a=alpha[y:y+h,x:x+w]
    a[:]=cv.resize(mask.astype('f'),(w,h),interpolation=cv.INTER_AREA)
    image=np.full((64,64,3),132.,'f')
    v=image[y:y+h,x:x+w]
    v+=(cv.resize(photo,(w,h),interpolation=cv.INTER_AREA)-132)*a[:,:,None]
    g=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
    dx=cv.Sobel(g,cv.CV_32F,1,0);dy=cv.Sobel(g,cv.CV_32F,0,1)
    mag,theta=cv.cartToPolar(dx,dy)
    angle=np.floor(theta*(8/np.pi)+.5).astype(int)%8
    cells=np.arange(64)//16
    group=(cells[:,None]*4+cells[None,:])*8+angle
    hist=np.bincount(group.ravel(),weights=mag.ravel(),minlength=128).reshape(16,8)
    hist=np.sqrt(hist/(hist.sum(1,keepdims=True)+180))
    shape=cv.resize(alpha,(10,10),interpolation=cv.INTER_AREA)
    luminance=cv.resize((g-132)/70,(7,7),interpolation=cv.INTER_AREA)
    # Centering the color histogram across classes is handled after projection.
    good=alpha>.6
    color=np.concatenate([np.histogram(c[good],bins=8,range=(0,256))[0] for c in cv.split(image)])
    return [shape.ravel(),hist.ravel(),luminance.ravel(),np.sqrt(color/max(1,color.sum()))]

def examples(lib):
    result={}
    for cls,vs in sorted(lib.db.items()):
        if cls.startswith('region') or cls=='person':continue
        for v in vs:
            for key,r in v['samples'].items():
                key=int(key)
                result[key]=(cls,int(r['image']),float(r['ratio']))
    return result

def train():
    lib=Bank()
    records=examples(lib)
    keys=sorted(records)
    labels=sorted({r[0] for r in records.values()})
    ids=np.array([records[k][1] for k in keys])
    y=np.array([labels.index(records[k][0]) for k in keys])
    feats=[]
    for k in keys:
        img=raw(lib,k);mask=paths(lib.get(k)['outline'])
        feats.extend([describe(im,m,records[k][2]) for im,m in [(img,mask),(img[:,::-1],mask[:,::-1])]])
    # Five folds keep all instances and mirror views from a photo out of its own classifier.
    blocks=[np.stack(b) for b in zip(*feats)]
    pred=np.zeros((len(y),len(labels)))
    fold=ids%5
    for f in range(5):
        train_ix=np.repeat(fold!=f,2)
        test_ix=~train_ix
        vectors=[]
        for b,w in zip(blocks,[.88,1.25,.70,.55]):
            z=b-b[train_ix].mean(0)
            vectors.append(w*z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-5))
        x=np.column_stack(vectors)
        t=x[train_ix];q=x[test_ix]
        target=np.eye(len(labels))[np.repeat(y,2)[train_ix]]
        target/=np.sqrt(1+target.sum(0,keepdims=True))
        # Linear ridge and a local class vote. Both see training crops only.
        beta=np.linalg.solve(t.T@t+2.5*np.eye(t.shape[1]),t.T@target)
        sim=q@t.T
        local=np.exp(3.8*(sim-sim.max(1,keepdims=True)))
        vote=(local@target)/local.sum(1,keepdims=True)
        scores=q@beta+.48*vote
        pred[fold==f]=scores.reshape(-1,2,len(labels)).mean(1)
    own=pred[np.arange(len(y)),y]
    p=pred.copy();p[np.arange(len(y)),y]=-np.inf
    margin=own-p.max(1)
    ranks=1+(p>own[:,None]).sum(1)
    out={}
    for c,label in enumerate(labels):
        u=np.flatnonzero(y==c)
        order=u[np.argsort(margin[u],kind='stable')]
        for at,i in enumerate(order):
            k=keys[i]
            out[str(k)]=dict(percentile=round((at+.5)/len(u),5),rank=int(ranks[i]),
                margin=round(float(margin[i]),6),competitor=labels[int(np.argmax(p[i]))],fold=int(fold[i]))
    save('support',out)
    info=dict(classes=len(labels),objects=len(keys),images=len(set(ids)),features=x.shape[1],
        top1=round(float((ranks==1).mean()),6),top5=round(float((ranks<=5).mean()),6))
    print(info);save('support_fit',info)
if __name__=='__main__':train()
