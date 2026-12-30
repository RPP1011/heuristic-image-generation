"""Predict semantic regions from a binary silhouette and its aspect ratio."""
from select_views import *
from collections import defaultdict
N=64
def warp(mask,src):
    vec=cv2.calcOpticalFlowFarneback(field(mask),field(src),None,.5,3,17,4,7,1.5,0)
    return np.indices((N,N),dtype='f')[::-1].transpose(1,2,0)+vec

def predict(rows,M,D,r,labels,cache):
    m=raster(r,N)
    err,f=rank(M,D,rows,r)
    ids=np.argsort(err)[:12]
    assert all(rows[i]['image_id']!=r['image_id'] for i in ids)
    maps0=[];weights=[]
    for j,i in enumerate(ids):
        q=rows[i]
        if i not in cache:cache[i]=maps(q,N,labels)
        z=cache[i]
        s=raster(q,N)
        if f[i]:z=z[:,::-1].copy();s=s[:,::-1].copy()
        if j==0:raw=z*m
        uv=warp(m,s)
        maps0.append(cv2.remap(z,uv,None,cv2.INTER_NEAREST))
        weights.append(np.exp(-(err[i]-err[ids[0]])/.045))
    stack=np.array(maps0)
    scores=[]
    for k in range(len(labels)+1):
        vote=((stack==k)*np.array(weights)[:,None,None]).sum(0)
        scores.append(cv2.GaussianBlur(vote,(3,3),.72)*(.55 if k==0 else 1))
    pred=np.argmax(scores,0).astype('uint8')*m
    return dict(nearest=raw,aligned=stack[0]*m,consensus=pred),[rows[j]['id'] for j in ids]

def score(true,pred):
    ids=np.union1d(true,pred)
    matched=0;total=0
    for i in ids:
        if not i:continue
        a=true==i;b=pred==i
        matched+=(a&b).sum();total+=(a|b).sum()
    return float(matched/max(total,1))

def main():
    train=eligible(load());val=eligible(load('val'))
    test=[];learned={};sizes={}
    rng=np.random.default_rng(4871)
    chosen=json.loads(Path('selection.json').read_text())
    for name,rows in sorted(train.items()):
        M,D=descriptor(rows)
        labels=sorted({p['part'] for r in rows+val[name] for p in r['parts']})
        cache={}
        for scene in [s for s in chosen if s['name']==name]:
            r=rows[scene['index']]
            results,ids=predict(rows,M,D,r,labels,cache)
            learned[str(r['id'])]=dict(mask=results['consensus'].tolist(),labels=labels,neighbors=ids)
        # Validation uses only images absent from training. Include all eligible instances.
        assert not {r['image_id'] for r in rows}&{r['image_id'] for r in val[name]}
        sizes[name]=[len(rows),len(val[name])]
        for r in val[name]:
            results,ids=predict(rows,M,D,r,labels,cache)
            truth=maps(r,N,labels)
            if not truth.any():continue
            test.append(dict(name=name,image=r['image_id'],id=r['id'],**{k:score(truth,v) for k,v in results.items()}))
        dump('learned',learned)
        print(name,sizes[name],len(test),flush=True)
    dump('validation',dict(sizes=sizes,rows=test))
    print('done',flush=True)
if __name__=='__main__':main()
