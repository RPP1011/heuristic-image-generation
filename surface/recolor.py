"""Learn a color edit from matched pairs of products sold in different colors."""
import hashlib,json,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from collect import convert,CLASSES
from scipy.ndimage import binary_erosion

def pairs():
    products={}
    rng=np.random.default_rng(1729)
    with zipfile.ZipFile('ut-zap50k-images.zip') as z,ThreadPoolExecutor(4) as pool:
        for path in sorted(z.namelist()):
            if not path.endswith('.jpg') or path.startswith('__'):continue
            if not any('/'+c+'/' in path for c in CLASSES):continue
            key=Path(path).name.split('.')[0]
            products.setdefault(key,[]).append(path)
        keys=[k for k,v in products.items() if len(v)>=2]
        rng.shuffle(keys)
        keys=keys[:6000]
        for i in range(0,len(keys),128):
            batch=keys[i:i+128]
            files=[z.read(n) for k in batch for n in rng.choice(products[k],2,replace=False)]
            data=list(pool.map(convert,files))
            for k,(a,m),(b,n) in zip(batch,data[::2],data[1::2]):
                if (m&n).sum()<.90*(m|n).sum():continue
                interior=binary_erosion(m&n,iterations=2)
                if interior.sum()<100:continue
                src,tgt=a[interior]/255.,b[interior]/255.
                if np.linalg.norm(src.mean(0)-tgt.mean(0))<.09:continue
                bucket=int(hashlib.sha256(k.encode()).hexdigest(),16)%10
                yield bucket,src,tgt

def basis(x,target):
    # A centered response conditioned on the change in mean color.
    avg=x.mean(0)
    d=target-avg
    gray=x.mean(1)
    sat=x.max(1)-x.min(1)
    local=np.column_stack([x,gray**2,gray**3,sat,gray*sat,(gray-avg.mean())**2,
                            np.maximum(gray-.70,0),np.maximum(.25-gray,0)])
    local-=local.mean(0)
    return (local[:,:,None]*np.r_[d,np.abs(d),np.linalg.norm(d)][None,None,:]).reshape(len(x),-1)

def transform(src,goal,weights):
    return np.clip(src+(goal-src.mean(0))+basis(src,goal)@weights,0,1)

def main():
    gram=np.zeros((70,70)); cross=np.zeros((70,3))
    held=[];count=0
    for bucket,a,b in pairs():
        if bucket<8:
            count+=1
            for src,tgt in [(a,b),(b,a)]:
                f=basis(src,tgt.mean(0))
                resid=(tgt-tgt.mean(0))-(src-src.mean(0))
                gram+=f.T@f/len(f);cross+=f.T@resid/len(f)
        else:held.append((bucket,a,b))
    def test(bucket,coef):
        errs=[]
        for split,a,b in held:
            if split!=bucket:continue
            goal=b.mean(0)
            flat=np.broadcast_to(goal,a.shape)
            add=np.clip(a+goal-a.mean(0),0,1)
            model=transform(a,goal,coef)
            errs.append([[np.abs(x-b).mean(),np.abs(x.mean(0)-goal).mean(),
                         abs(x.mean(1).std()-b.mean(1).std())] for x in (flat,add,model,.5*add+.5*model)])
        return np.array(errs)
    choices=(.001,.01,.1,1.,10.)
    weights=[np.linalg.solve(gram+t*np.eye(len(gram)),cross) for t in choices]
    validation=[test(8,w)[:,2,0].mean() for w in weights]
    i=int(np.argmin(validation))
    score=test(9,weights[i])
    stats=dict(train=count,validation=sum(k==8 for k,_,_ in held),test=len(score),penalty=choices[i],
               metrics=['MAE','mean_color_error','contrast_error'],
               win_rate=float((score[:,2,0]<score[:,1,0]).mean()))
    for k,label in enumerate(('flat','shift','learned','half')):
        stats[label]=score[:,k].mean(0).tolist()
    stats['half_win_rate']=float((score[:,3,0]<score[:,1,0]).mean())
    print(stats,flush=True)
    Path('color.json').write_text(json.dumps(dict(stats=stats,weights=weights[i].round(7).tolist()),indent=1)+'\n')
if __name__=='__main__':main()
