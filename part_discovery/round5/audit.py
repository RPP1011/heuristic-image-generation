"""Independent similarity and evaluation-only checks. No outcome reaches generation."""
from round5.synthesize import *
from round5.shared import work
def unit(imgs):
    z=imgs.astype('f').reshape(len(imgs),-1)
    z-=z.mean(1,keepdims=True)
    return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)
def desc(imgs):
    a=imgs.astype('f').reshape(-1,10,4,10,4)
    return np.hstack([unit(a.mean((2,4))),unit(a.std((2,4)))])
def fit_probe():
    imgs,b=data('name');v=np.load(root/'name_iou.npy')
    pos=np.flatnonzero(v>=.20);neg=np.flatnonzero(v==0)
    rng=np.random.default_rng(9021)
    sel=np.r_[pos,rng.choice(neg,len(pos)*8,replace=False)]
    x=desc(imgs[sel]);t=np.zeros(len(sel));t[:len(pos)]=1
    m=x.mean(0);x-=m
    w=np.linalg.solve(x.T@x+np.eye(x.shape[1])*5,x.T@(t-t.mean()))
    return w,t.mean()-m@w
def score(imgs,w,b):
    return np.concatenate([desc(imgs[j:j+2048])@w+b for j in range(0,len(imgs),2048)])
def main():
    w,b=fit_probe();np.savez(root/'eval_only.npz',w=w,b=b)
    n=score(data('name')[0],w,b)
    cutoff=np.quantile(n[np.load(root/'name_iou.npy')==0],.99)
    result={'threshold':float(cutoff),'arms':{}}
    for split in ['cars','bikes']:
        x=score(data(split)[0],w,b)
        iou=np.load(root/(split+'_iou.npy'))
        result[split]={'pos_rate':float((x[iou>=.20]>=cutoff).mean()),'neg_rate':float((x[iou==0]>=cutoff).mean())}
        print(split,result[split])
    r=json.loads((root/'ranking.json').read_text())
    imgs,boxes=data('train')
    rng=np.random.default_rng(8831)
    group=np.stack([np.flatnonzero(np.diff(np.r_[-1,boxes[:,0]]))])[0]
    random=[];repeat=[]
    for j in range(16):
        ix=rng.choice(len(group),32,replace=False)
        idx=group[ix]+rng.integers(0,np.diff(np.r_[group,len(imgs)])[ix])
        z,_=align(imgs[idx].astype('f'))
        random.append(sample(dctfit(z),16,998+j))
    rand=np.vstack(random)
    result['random_above']=float((score(rand,w,b)>=cutoff).mean())
    np.savez_compressed(root/'random.npz',imgs=rand)
    gen=[]
    for k in arms:
        f=np.load(root/k/'draws.npz')
        j=np.flatnonzero(f['keys']==r[k][0])[0]
        gen.append(f['imgs'][j])
    x=unit(np.vstack(gen))
    sims=[];pick=[]
    for j in range(0,len(imgs),4096):
        z=x@unit(imgs[j:j+4096]).T
        sims.append(z.max(1));pick.append(z.argmax(1)+j)
    best=np.argmax(sims,axis=0)
    idx=np.stack(pick)[best,np.arange(len(x))].reshape(-1,16)
    peak=np.max(sims,axis=0).reshape(-1,16)
    for h,k in enumerate(arms):
        samples=gen[h];sim=unit(samples)@unit(samples).T
        probe=score(samples,w,b)
        perm=rng.permutation(16)
        shuffled=samples.reshape(16,4,10,4,10).transpose(0,1,3,2,4).reshape(16,16,10,10)[:,perm].reshape(16,4,4,10,10).transpose(0,1,3,2,4).reshape(16,40,40)
        wide=np.load(root/k/'wide.npz')['draws']
        base=np.load(work/(k+'_raw.npy'))
        z=unit(wide.reshape(-1,80,80))@unit(base).T
        p=z.argmax(1).reshape(3,16)
        np.savez_compressed(root/k/'comparisons.npz',nearest=imgs[idx[h]],wide_nearest=base[p],shuffled=shuffled)
        d={'primary_above':int((probe>=cutoff).sum()),'permuted_above':int((score(shuffled,w,b)>=cutoff).sum()),'probe':probe.tolist(),
            'pair_similarity':float(sim[np.triu_indices(16,1)].mean()),'nearest':peak[h].tolist(),'nearest_id':idx[h].tolist(),
            'max_corr':float(peak[h].max()),'mean_corr':float(peak[h].mean()),'wide_max':z.max(1).reshape(3,16).tolist(),
            'wide_pair_mean':[float((unit(a)@unit(a).T)[np.triu_indices(16,1)].mean()) for a in wide]}
        result['arms'][k]=d
        print(k,d['primary_above'],d['permuted_above'],d['pair_similarity'],d['mean_corr'],d['max_corr'],np.max(d['wide_max'],1),d['wide_pair_mean'])
    (root/'audit.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__':main()
