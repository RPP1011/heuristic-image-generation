"""Sample new programs by composing rules from multiple training products."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from scipy.ndimage import label
from grammar import parse,expand
from evaluate import render,iou

def groups(masks):
    desc=masks.reshape(-1,16,4,16,4).mean((2,4)).reshape(len(masks),256)
    model=MiniBatchKMeans(n_clusters=80,n_init=3,random_state=4,batch_size=512)
    return model.fit_predict(desc)

def draw(indices,rows,masks,rules,rng):
    # Average a few silhouettes to choose a target. All candidate subprograms
    # come from other members of the cluster, one use per source at most.
    sample=rng.choice(indices,size=min(len(indices),27),replace=False)
    target=masks[sample[:3]].mean(0,dtype=np.float32)
    pool=[]
    for i in sample[3:]:
        for node in parse(rows[i],rules):
            pool.append((i,node,render(expand(node,rules))))
    sources=np.array([i for i,n,img in pool])
    coverage=np.stack([img for i,n,img in pool]).reshape(len(pool),-1).astype(np.float32)
    chosen=[]
    output=np.zeros(4096,bool)
    gain=target.ravel()*2-1
    available=np.ones(len(pool),bool)
    for step in range(24):
        value=coverage@(gain*(~output))
        value[~available]=-1
        if value.max()<6:break
        # A randomized greedy rule, favoring high gains while retaining diversity.
        contenders=np.where(value>=.74*value.max())[0]
        k=int(rng.choice(contenders))
        i,node,img=pool[k]
        available[sources==i]=False
        output|=img.ravel()
        chosen.append(node)
    # Control draws as many random roots from this same pool, also without
    # repeating a source. It sees the cluster, not the coverage score.
    baseline=np.zeros_like(output)
    valid=np.ones(len(pool),bool)
    for _ in chosen:
        k=rng.choice(np.where(valid)[0])
        baseline |= coverage[k].astype(bool)
        valid[sources==sources[k]]=False
    target=target>=.5
    return chosen,output.reshape(64,64),baseline.reshape(64,64),target

def contact(imgs):
    canvas=Image.new('RGB',(8*125+14,4*125+14),'#e0e6e5')
    for k,mask in enumerate(imgs[:32]):
        img=np.full((64,64,3),255,np.uint8)
        img[mask]=[25,66,74]
        canvas.paste(Image.fromarray(img).resize((120,120),Image.Resampling.NEAREST),
                     (10+125*(k%8),10+125*(k//8)))
    canvas.save('samples.png')

def main():
    data=np.load('masks.npz')
    tr=data['split']<8
    rows=np.load('disks.npy')[tr]
    masks=np.unpackbits(data['bits'][tr],axis=2).astype(bool)
    rules=json.loads(Path('grammar.json').read_text())
    group=groups(masks)
    rng=np.random.default_rng(1792)
    valid=np.where(np.bincount(group)[group]>=20)[0]
    print('eligible products',len(valid),flush=True)
    lookup={g:np.where(group==g)[0] for g in np.unique(group)}
    gens=[draw(lookup[group[i]],rows,masks,rules,rng) for i in rng.choice(valid,512)]
    programs,imgs,baseline,targets=zip(*gens)
    contact(imgs)
    fingerprints={np.packbits(render([(int(r),int(x),int(y)) for r,x,y in row if r>=0])).tobytes() for row in rows}
    def summary(samples):
        packed=[np.packbits(a).tobytes() for a in samples]
        return dict(unique=len(set(packed)),matches=sum(v in fingerprints for v in packed),
            connected=float(np.mean([label(a,structure=np.ones((3,3)))[1]==1 for a in samples])),
            target_iou=float(np.mean([iou(a,b) for a,b in zip(samples,targets)])),
            area=float(np.mean([a.sum() for a in samples])))
    result=dict(draws=len(imgs),products=len(valid),greedy=summary(imgs),random=summary(baseline),
                sources=float(np.mean(list(map(len,programs)))),
                uses_macros=sum(any(n[0]>=8 for n in nodes) for nodes in programs))
    print(result)
    Path('generation.json').write_text(json.dumps(result,indent=2)+'\n')
    Path('programs.json').write_text(json.dumps(programs[:32])+'\n')
if __name__=='__main__':main()
