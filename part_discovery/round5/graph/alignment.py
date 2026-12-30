"""Training-only diagnostic of whether top-ranked members align spatially."""
from round5.graph.run import ROOT,data,np,K,distinct,json,unit

def main():
    imgs,boxes=data('train')
    with np.load(ROOT/'train.npz') as f:
        ids,scores=f['ids'],f['scores']
    groups=np.split(np.argsort(ids,kind='stable'),np.cumsum(np.bincount(ids,minlength=K))[:-1])
    rows=[]
    for j,ind in enumerate(groups):
        p=distinct(ind,scores[ind],boxes[:,0],24)
        if len(p)<12:continue
        a=imgs[p].astype('f')
        def crop(y,x):
            z=a[:,4+y:36+y,4+x:36+x].reshape(len(p),-1)
            return unit(z-z.mean(1,keepdims=True))
        base=crop(0,0)
        def pair(y,x):
            mat=base@crop(y,x).T
            return float((mat.sum()-mat.trace())/(len(p)*(len(p)-1)))
        match=pair(0,0)
        moved=np.mean([pair(y,x) for y,x in [(4,0),(-4,0),(0,4),(0,-4)]])
        rows.append(dict(id=j,n=len(p),aligned=match,shifted=float(moved),delta=float(match-moved)))
    out=dict(n=len(rows),improved=sum(row['delta']>0 for row in rows),
             median={k:float(np.median([row[k] for row in rows])) for k in ['aligned','shifted','delta']})
    print(out)
    out['rows']=rows
    (ROOT/'alignment.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
