"""Learn joint pose, prop placement and contact distributions by k-means and counts."""
from collections import Counter,defaultdict
import numpy as np
from sklearn.cluster import KMeans
from pathlib import Path
import json,math

def fit(rows,words):
    pose=np.array([r['joints'] for r in rows])
    dims=np.log([r['dims'] for r in rows])
    offset=np.array([r['offset'] for r in rows])
    gap=np.array([r['gap'] for r in rows])
    role=gap[:,:6].reshape(-1,3,2).min(axis=2)
    v=np.column_stack([pose.reshape(len(rows),-1)*.39,offset,dims*.68,np.minimum(role,1)*.83])
    n=min(16,max(1,round(len(v)**.48*.6)))
    km=KMeans(n_clusters=n,random_state=217,n_init=8).fit(v)
    bag=[set(w for i in r['captions'] for w in words[str(i)].split() if len(w)>2) for r in rows]
    count=Counter(w for terms in bag for w in terms)
    out=[]
    for j,center in enumerate(km.cluster_centers_):
        ids=np.flatnonzero(km.labels_==j)
        if len(ids)<max(4,len(rows)*.01):continue
        d=np.linalg.norm(v[ids]-center,axis=1)
        core=ids[np.argsort(d)[:max(4,int(.55*len(ids)))]]
        # Blend the central observation with the cluster core. Limit shortening at bends.
        def mean(x):return (.63*x[core[0]]+.37*x[core].mean(axis=0)).round(4).tolist()
        votes=Counter(w for i in ids for w in bag[i])
        terms={}
        for w,num in count.items():
            if num<5 or num>.88*len(rows):continue
            expected=len(ids)*num/len(rows)
            score=math.log((votes[w]+2)/(expected+2))*num/(num+8)
            if abs(score)>.18:terms[w]=round(score,3)
        terms=dict(sorted(terms.items(),key=lambda it:(-abs(it[1]),it[0]))[:44])
        # Estimate which region consistently approaches the segmented prop.
        dist=np.median(role[core],axis=0)
        anchor=int(np.argmin(dist))
        closest=int(np.argmin(gap[core[0],anchor*2:anchor*2+2]))
        joint=[5,11,7][anchor]+closest
        out.append(dict(n=len(ids),joints=mean(pose),dims=mean(dims),offset=mean(offset),
            distance=dist.round(4).tolist(),anchor=joint,words=terms,
            center=[rows[core[0]][k] for k in ('pid','oid')],members=len(core)))
    return out

def main():
    words=json.loads(Path('words.json').read_text())
    groups=defaultdict(list)
    for r in json.loads(Path('examples.json').read_text()):groups[r['name']].append(r)
    params={name:fit(rows,words) for name,rows in sorted(groups.items()) if len(rows)>=12}
    result=dict(size={k:len(v) for k,v in sorted(groups.items())},modes=params)
    Path('motions.json').write_text(json.dumps(result,sort_keys=True,separators=(',',':'))+'\n')
    print(len(params),sum(map(len,params.values())),sum(sum(r['n'] for r in v) for v in params.values()))
    for name in ('tennis racket','skateboard','horse','umbrella','bicycle','bench'):
        print(name,[(r['n'],r['anchor'],round(min(r['distance']),2)) for r in params[name][:5]])
if __name__=='__main__':main()
