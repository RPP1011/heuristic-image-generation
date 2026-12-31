"""All-label recognition and resemblance audit. External judge only runs on baked pixels."""
from pathlib import Path
import json,sys
import numpy as np
modes=['fluent','catalog','blocks','inlay','cross']
def save(key,obj):Path(key+'.json').write_text(json.dumps(obj,separators=(',',':'))+'\n')
def read(key):return json.loads(Path(key+'.json').read_text())
def bake():
    from inlay import original,compile_object,decode,cv
    from pieces import programs
    labels=sorted(programs())
    def plate(x):
        a=x[:,:,3:]/255.
        return (x[:,:,:3][:,:,::-1]*a+np.array([244,242,236])*(1-a)).round().astype('uint8')
    def descriptor(x):
        return cv.resize(plate(x),(24,24),interpolation=cv.INTER_AREA).ravel().astype('f')/255
    meta=[];corpus=[];query=[];batch=[]
    for i,label in enumerate(labels):
        seed=760113+i
        ops={m:compile_object(label,m,seed) for m in modes[2:]}
        view=ops['cross']['first']
        raw={k:original(label,k) for k in programs()[label]}
        for im in raw.values():
            corpus.extend([descriptor(im),descriptor(im[:,::-1])])
        images=[raw['fluent'],raw[view]]+[decode(op) for op in ops.values()]
        batch.extend(map(plate,images))
        query.extend(map(descriptor,images[2:]))
        a=images[1][:,:,3]>127
        def iou(im):
            b=im[:,:,3]>127
            return round(float((a&b).sum()/(a|b).sum()),5)
        meta.append(dict(label=label,first=view,n=len(ops['inlay']['pieces']),matched=len(ops['cross']['pairs']),
                    iou=list(map(iou,images[2:])),different=bool(np.any(images[-1]!=images[-2]))))
    x=np.stack(corpus);y=np.stack(query)
    z=(x*x).sum(1)
    for start in range(0,len(y),96):
        b=y[start:start+96]
        d=np.maximum(0,z-2*b@x.T+(b*b).sum(1)[:,None])
        for j,k in enumerate(d.argmin(1)):
            i=(j+start)//3
            row=meta[i]
            row.setdefault('nearest',[]).append([int(k)//6,round(float(np.sqrt(d[j,k]/x.shape[1])),6)])
    np.save('plates.npy',np.stack(batch))
    save('plates',meta)
    print('BAKED',len(batch),flush=True)
def judge():
    import torch,open_clip
    from PIL import Image
    rows=read('plates')
    x=np.load('plates.npy',mmap_mode='r')
    M='ViT-B-32-quickgelu'
    model,_,prep=open_clip.create_model_and_transforms(M,pretrained='openai',device='cuda')
    model.eval()
    with torch.inference_mode():
        texts=open_clip.get_tokenizer(M)(['a drawing of a '+r['label'] for r in rows])
        vocab=torch.cat([model.encode_text(t.cuda(),normalize=True) for t in texts.split(128)])
        for i in range(0,len(x),64):
            images=torch.stack([prep(Image.fromarray(a)) for a in x[i:i+64]])
            logits=(model.encode_image(images.cuda(),normalize=True)@vocab.T).cpu().numpy()
            for j,s in enumerate(logits):
                k=(i+j)//len(modes)
                rows[k].setdefault('rank',[]).append(1+int((s>s[k]).sum()))
    save('isolated_rows',rows)
def report():
    rows=read('isolated_rows')
    r=np.array([q['rank'] for q in rows])
    assert r.shape==(852,5)
    stats=dict(subjects=len(rows),median_parts=float(np.median([q['n'] for q in rows])),
               changed=sum(q['different'] for q in rows),matched=sum(q['matched'] for q in rows))
    rng=np.random.default_rng(76112)
    for i,m in enumerate(modes):
        s=stats[m]=dict(top1=int((r[:,i]==1).sum()),top5=int((r[:,i]<=5).sum()))
        if i<2:continue
        s['median_iou']=float(np.median([q['iou'][i-2] for q in rows]))
        d=[q['nearest'][i-2] for q in rows]
        s['same_label']=sum(k==v[0] for k,v in enumerate(d))
        s['nearest_rmse']=np.percentile([v[1] for v in d],[5,50,95]).round(5).tolist()
        for b in {1,i-1}:
            delta=(r[:,i]==1).astype('f')-(r[:,b]==1)
            boot=np.array([rng.choice(delta,(250,len(r))).mean(1) for _ in range(40)])
            s['vs_'+modes[b]]=[round(float(delta.mean()),5)]+np.percentile(boot,[2.5,97.5]).round(5).tolist()
    print(stats)
    save('isolated',stats)
if __name__=='__main__':
    for action in sys.argv[1:]:{'bake':bake,'judge':judge,'report':report}[action]()
