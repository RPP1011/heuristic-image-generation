"""Score distributions of group layouts on held-out COCO boxes, independently of images."""
from pathlib import Path
from collections import defaultdict
import json,sys,subprocess
import numpy as np

METHODS=['grid','pooled','raw','gather']

def features(x):
    x=np.asarray(x)
    p=x[:,:,:2];s=x[:,:,2]
    unit=s.max(1)
    extent=np.ptp(p,axis=1)/unit[:,None]
    sizes=s/unit[:,None]
    d=np.linalg.norm(p[:,:,None,:]-p[:,None,:,:],axis=3)
    ratio=2*d/(s[:,:,None]+s[:,None,:])
    nn=np.min(ratio+100*np.eye(s.shape[1]),axis=2)
    return np.column_stack([np.log1p(extent),sizes.std(1),np.log1p(nn.mean(1)),np.maximum(0,1-nn).mean(1)])

def dist(x,y):
    return np.sqrt(np.maximum(0,(x*x).sum(1)[:,None]+(y*y).sum(1)-2*x@y.T))

def measure():
    from fit import groups,descriptor
    data=defaultdict(list)
    for (image,k),b in groups('val').items():
        if not 2<=len(b)<=6:continue
        x=descriptor(b)
        if x is not None:data[k,len(b)].append((image,x))
    js="""
    const fs=require('fs'),groups=JSON.parse(fs.readFileSync('groups.json','utf8'));
    const init=new Function('function inlayEngine(){return {}};'+fs.readFileSync('../habitat/habitat.js','utf8')+'\\n'+fs.readFileSync('gather.js','utf8')+';return gatherEngine;')();
    const model=init({groups,atlas:{},places:{}});
    const rows=JSON.parse(fs.readFileSync(0,'utf8'));
    const results=rows.map(([name,n])=>['grid','pooled','raw','gather'].map(m=>Array.from({length:64},(_,seed)=>model.layout({name,n},seed,m,{}).points)));
    console.log(JSON.stringify(results));
    """
    preds=json.loads(subprocess.check_output(['node','-e',js],input=json.dumps(list(data)).encode()))
    rows=[]
    for ((name,n),examples),sim in zip(data.items(),preds):
        target=features([x for _,x in examples])
        scores=[]
        for projected in sim:
            samples=features(projected)
            # Energy score of the finite 64-seed empirical distribution.
            scores.append(dist(target,samples).mean(1)-.5*dist(samples,samples).mean())
        for (image,_),s in zip(examples,np.stack(scores,1)):
            rows.append([image,name,n,*s.round(7).tolist()])
    Path('geometry.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
    report()

def report():
    rows=json.loads(Path('geometry.json').read_text())
    models=json.loads(Path('groups.json').read_text())['models']
    for scope in ['all','conditional','people','nonhuman','two','three_plus']:
        sub=[r for r in rows if {'all':True,'conditional':r[1]+'|'+str(r[2]) in models,
            'people':r[1]=='person','nonhuman':r[1]!='person','two':r[2]==2,'three_plus':r[2]>2}[scope]]
        im,idx=np.unique([r[0] for r in sub],return_inverse=True)
        idx=idx.ravel()
        scores=np.asarray([r[3:] for r in sub])
        sums=np.stack([np.bincount(idx,weights=x) for x in scores.T],1)
        counts=np.bincount(idx)
        rng=np.random.default_rng(915)
        draws=[]
        for _ in range(50):
            j=rng.integers(len(im),size=(100,len(im)))
            draws.append(sums[j].sum(1)/counts[j].sum(1)[:,None])
        a=np.concatenate(draws)
        print(scope,len(im),len(sub),dict(zip(METHODS,scores.mean(0).round(5).tolist())),
            'gather minus pooled',np.percentile(a[:,3]-a[:,1],[2.5,97.5]).round(5))
if __name__=='__main__':{'measure':measure,'report':report}[sys.argv[1]]()
