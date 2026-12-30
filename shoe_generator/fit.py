from engine import *

def kmeans(x,k,iterations=15):
    centers=x[t.randperm(len(x),device=D)[:k]]
    for _ in range(iterations):
        label=closest(x,centers)
        counts=t.bincount(label,minlength=k)
        total=t.zeros_like(centers).index_add_(0,label,x)
        centers=t.where(counts[:,None]>0,total/counts[:,None].clamp_min(1),centers)
    return centers,closest(x,centers)

def dictionary(images):
    out={}
    for s in (32,64):
        pairs=[]
        for block in images.split(128):
            hi=pool(block,s)
            lo=pool(hi,s//2)
            x,scale=descriptor(lo)
            y=(hi-up(lo,s)).mean(1).reshape(-1,s//2,2,s//2,2).transpose(2,3).reshape(-1,4)/scale
            ids=t.where(scale[:,0]>.041)[0]
            pick=ids[t.randperm(len(ids),device=D)[:20000]]
            pairs.append(t.cat([x[pick],y[pick]],1))
        a=t.cat(pairs)
        centers,labels=kmeans(a[:,:25],192,18)
        # Closed-form ridge solve in each cell and covariance of remaining errors
        moment=t.zeros(len(centers),29,29,device=D)
        for rows,ix in zip(a.split(16384),labels.split(16384)):
            moment.index_add_(0,ix,rows[:,:,None]*rows[:,None])
        moment/=t.bincount(labels,minlength=len(centers)).clamp_min(1)[:,None,None]
        reg=t.linalg.solve(moment[:,:25,:25]+.018*t.eye(25,device=D),moment[:,:25,25:])
        b=t.cat([-reg,t.eye(4,device=D).expand(len(reg),4,4)],1)
        cov=b.transpose(1,2)@moment@b
        lam,v=t.linalg.eigh(cov)
        out[f"c{s}"]=centers
        out[f"w{s}"]=reg
        out[f"l{s}"]=lam.clamp_min(0).sqrt()[:,:,None]*v.transpose(1,2)
    return out

def fit(data,k,rank):
    fields,high=data
    x=fields.flatten(1)
    if high is not None:
        luma=up(fields[:,:,:,1:].mean(3)[:,None],32)
        x=t.cat([x,high[:,0].flatten(1),(high[:,1:]-luma).flatten(1)],1)
    feature=t.cat([fields[:,:,:,0:1]*2.5,fields[:,:,:,1:]],3).flatten(1)
    _,labels=kmeans(feature,k)
    count=t.bincount(labels,minlength=k)
    means=[]
    axes=[]
    weights=[]
    for i in range(k):
        if count[i]<rank+3: continue
        rows=x[labels==i]
        mu=rows.mean(0)
        rows=rows-mu
        # Eigenvectors of the sample Gram matrix mapped to feature space
        if len(rows)<x.shape[1]:
            _,u=t.linalg.eigh(rows@rows.T)
            a=u[:,-rank:].T@rows/(len(rows)-1)**.5
        else:
            l,v=t.linalg.eigh(rows.T@rows/(len(rows)-1))
            a=v[:,-rank:].T*l[-rank:,None].clamp_min(0).sqrt()
        means.append(mu)
        axes.append(a)
        weights.append(len(rows))
    if not weights: raise ValueError("insufficient examples")
    a=t.stack(axes)
    scale=a.abs().amax(2).clamp_min(1e-6)/127
    return dict(mean=t.stack(means),axes=(a/scale[:,:,None]).round().to(t.int8),
                scale=scale,prob=tensor(weights)/sum(weights))
