"""Evaluate visible geometry and category transfer. No neural features or weights."""
import numpy as np
import json
from pathlib import Path
from scipy.ndimage import binary_closing, label, binary_erosion
from sklearn.metrics import balanced_accuracy_score
from sklearn.linear_model import RidgeClassifier
from paint import load,neighbors,pairs,assemble,warp,composite,contact

def describe(batch):
    g=1-batch.mean(3).astype('f')/255
    def cells(a):
        return a.reshape(len(a),16,4,16,4).mean((2,4)).reshape(len(a),-1)
    return np.hstack([cells(g),cells(abs(np.diff(g,axis=1,prepend=0)))*2,
                      cells(abs(np.diff(g,axis=2,prepend=0)))*2]).astype('f')

def extract(imgs):
    return np.stack([binary_closing(a.min(2)<237) for a in imgs])

def iou(a,b):
    return (a&b).sum((1,2))/(a|b).sum((1,2))

def measure(images,reference,clf,labels):
    fg=extract(images)
    pred=clf.predict(describe(images))
    inside=np.array([binary_erosion(m,iterations=2) for m in fg])
    g=images.mean(3)/255
    grad=abs(np.diff(g,axis=1))
    stats=dict(balanced_accuracy=float(balanced_accuracy_score(labels,pred)),
               interior_gradient=float(grad[inside[:,1:]&inside[:,:-1]].mean()),
               mean_coverage=float(fg.mean()))
    if reference is not None:stats['mask_iou']=float(iou(fg,reference).mean())
    return stats

def main(inside=True):
    rgb,mask,y,tr,test=load()
    X=rgb[tr];m=mask[tr];real=rgb[test];target=mask[test];labels=y[test]
    train=np.concatenate([describe(batch) for batch in np.array_split(X,36)])
    clf=RidgeClassifier(alpha=1,class_weight='balanced').fit(train,y[tr])
    methods={}
    methods['real']=measure(real,target,clf,labels)
    print('real',methods['real'],flush=True)
    raw,blur,learned=np.unpackbits(np.load('heldout.npz')['bits'],axis=3).astype(bool)
    rng=np.random.default_rng(4272)
    # All methods receive the same pair of training products matched to raw geometry.
    idx=pairs(neighbors(m,raw),rng)
    bad=np.array([rng.choice(len(X),2,replace=False) for _ in raw])
    examples=[]
    scores={}
    for name,shapes,choice in [('hard',raw,idx),('blur',blur,idx),('learned',learned,idx),
                               ('flat',learned,idx),('unaligned',learned,idx),('random',learned,bad)]:
        imgs=[]
        for a,p in zip(shapes,choice):
            if name=='flat':
                im=composite(np.full((64,64,3),.35),a,inside)
            else:im=assemble(X,m,p,a,aligned=name!='unaligned',inside=inside)[0]
            imgs.append(im)
        imgs=np.stack(imgs)
        methods[name]=measure(imgs,target,clf,labels)
        scores[name]=iou(extract(imgs),target)
        examples.append(imgs[:8])
        print(name,methods[name],flush=True)
    paired=scores['learned']-scores['blur']
    ci=np.percentile(rng.choice(paired,(2000,len(paired))).mean(1),[2.5,97.5])
    generated=np.load('generated.npz')
    fresh=generated['images']
    packed=np.packbits(extract(fresh),axis=2)
    corpus={v.tobytes() for v in np.packbits(m,axis=2)}
    f=generated['fractions']
    pick=generated['donors']
    assert np.all(pick[:,0]!=pick[:,1])
    def fingerprints(stack):return {hash(v.tobytes()) for v in stack}
    gstat=dict(n=len(fresh),unique=len(fingerprints(fresh)),exact_matches=len(fingerprints(fresh)&fingerprints(X)),
               matching_masks=sum(v.tobytes() in corpus for v in packed),
               contribution_A=np.percentile(f,[0,5,50,95,100]).tolist(),
               max_donor_mask_iou=float(np.maximum(iou(extract(fresh),m[pick[:,0]]),iou(extract(fresh),m[pick[:,1]])).mean()))
    print(gstat,ci,flush=True)
    Path('metrics.json' if inside else 'initial.json').write_text(json.dumps(dict(test=len(real),train=len(X),methods=methods,
                 paired_95ci=ci.tolist(),fresh=gstat),indent=2)+'\n')
    contact(np.concatenate(examples),'comparison.png' if inside else 'initial.png')
if __name__=='__main__':
    import sys
    main('--symmetric' not in sys.argv)
