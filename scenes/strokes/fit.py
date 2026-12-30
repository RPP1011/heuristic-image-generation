"""Fit a shared alphabet of normalized pen motions and multi-drawing object programs."""
from pathlib import Path
import hashlib,json,gzip
import cv2,numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans,KMeans
from prompts import HELD,SEEN

N=17
def load(name):
    path=Path('drawings',name+'.json')
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==manifest['vectors'][name]
    return json.loads(raw)

def trace(stroke,n=N):
    x,y=stroke
    if len(x)<2:return None
    a=np.column_stack([x,y]).astype(float)
    d=np.r_[0,np.linalg.norm(np.diff(a,axis=0),axis=1).cumsum()]
    if d[-1]<3:return None
    return np.stack([np.interp(np.linspace(0,d[-1],n),d,col) for col in a.T],axis=1)

def normalized(curve):
    # Similarity transform from a unit horizontal chord into the stroke coordinate system.
    a=curve-curve[0];x,y=a[-1]
    return (a[1:-1]@np.array([[x,-y],[y,x]])/max(1,x*x+y*y)).ravel()

def segments(p):
    # Split until the chord represents a local, non-degenerate direction.
    def part(a,b):
        q=p[a:b+1]
        length=np.linalg.norm(np.diff(q,axis=0),axis=1).sum()
        d=np.linalg.norm(q[0]-q[-1])
        if b-a>1 and (d<length*.72 or (d>78 and b-a>=4)):
            m=(a+b)//2
            yield from part(a,m);yield from part(m,b)
        elif d>1:
            u=np.linspace(a,b,5)
            yield np.stack([np.interp(u,np.arange(N),c) for c in p.T],axis=1)
    yield from part(0,len(p)-1)

def learn(names):
    rng=np.random.default_rng(6631)
    train=[]
    for name in names:
        for drawing in load(name)[:22]:
            for st in drawing[:18]:
                curve=trace(st)
                if curve is None:continue
                for arc in segments(curve):
                    if np.linalg.norm(arc[-1]-arc[0])>=6:train.append(normalized(arc))
    samples=np.asarray(train)
    samples=samples[rng.permutation(len(samples))[:80000]]
    m=MiniBatchKMeans(n_clusters=96,batch_size=1024,n_init=3,random_state=33).fit(samples)
    return np.round(m.cluster_centers_,4)

def prepare(drawings):
    valid=[]
    for i,drawing in enumerate(drawings):
        st=[p for p in map(trace,drawing) if p is not None]
        if not 1<=len(st)<=38:continue
        strokes=np.stack(st)
        ends=strokes.reshape(-1,2)
        size=np.ptp(ends,axis=0)
        if max(size)<120:continue
        strokes+=127.5-(ends.max(0)+ends.min(0))*.5
        ink=np.zeros((48,48),np.uint8)
        cv2.polylines(ink,list(np.rint(strokes*47/255).astype(np.int32)),False,255,2)
        field=cv2.resize(cv2.GaussianBlur(ink,(7,7),1.45),(16,16),interpolation=cv2.INTER_AREA).astype(float).ravel()
        field/=max(1,np.linalg.norm(field))
        valid.append((i,strokes,field))
    return valid

def blend(anchor,neighbors):
    # Match whole strokes using position and forward/reverse path distance.
    votes=[[p] for p in anchor]
    for other in neighbors:
        def distance(q):return cdist(anchor.reshape(len(anchor),-1),q.reshape(len(q),-1))/np.sqrt(N)
        f=distance(other);b=distance(other[:,::-1])
        cost=np.minimum(f,b)
        for i,j in zip(*linear_sum_assignment(cost)):
            if cost[i,j]<39:votes[i].append(other[j] if f[i,j]<=b[i,j] else other[j,::-1])
    return [(.42*row[0]+.58*np.median(row,axis=0),len(row)) for row in votes]

def fit(name,codes):
    group=prepare(load(name))
    x=np.stack([r[2] for r in group])
    counts=np.array([len(r[1]) for r in group])
    center=np.median(counts)
    dist=cdist(x,x)+.06*np.abs(np.log(counts[:,None]/counts))
    central=np.sort(dist,axis=1)[:,1:17].mean(1)+.086*np.abs(np.log(counts/center))
    labels=KMeans(n_clusters=5,random_state=487,n_init=6).fit_predict(x)
    order=np.argsort(central)
    picks=[]
    for j in order:
        if sum(labels==labels[j])<6:continue
        if all(labels[j]!=labels[k] for k in picks):picks.append(j)
        if len(picks)==3:break
    if not picks:picks=[order[0]]
    models=[]
    for key in picks:
        others=[k for k in np.argsort(dist[key]) if k!=key][:10]
        paths=blend(group[key][1],[group[k][1] for k in others])
        ops=[]
        for curve,n in paths:
            row=[]
            for a in segments(curve):
                t=int(np.argmin(np.sum((normalized(a)-codes)**2,axis=1)))
                if not row:row=[int(round(a[0,0])),int(round(a[0,1])),n]
                row.extend([int(round(a[-1,0])),int(round(a[-1,1])),t])
            if row:ops.append(row)
        models.append(dict(fit=[group[k][0] for k in [key,*others]],strokes=ops))
    return models

def save(k,data):
    raw=json.dumps(data,separators=(',',':'),sort_keys=True).encode()
    blob=gzip.compress(raw,compresslevel=9,mtime=0)
    path=Path('checkpoint');path.mkdir(exist_ok=True)
    for f in path.glob(k+'*.chunk'):f.unlink()
    for i in range(0,len(blob),470000):(path/f'{k}{i//470000:02d}.chunk').write_bytes(blob[i:i+470000])
    print(k,len(blob),hashlib.sha256(blob).hexdigest(),flush=True)

def main():
    import sys
    from multiprocessing import Pool
    global manifest
    manifest=json.loads(Path('data_hashes.json').read_text())
    supported=sorted(set(manifest['vectors'])-set(HELD))
    if '--extend' in sys.argv:
        library=json.loads(gzip.decompress(b''.join(f.read_bytes() for f in sorted(Path('checkpoint').glob('base*.chunk')))))
        names=sorted(HELD);codes=np.array(library['arcs'])
    else:
        names=supported
        pool=sorted(set(supported)-set(SEEN))
        print('alphabet',len(pool),flush=True)
        codes=learn(pool)
    with Pool(5) as workers:
        programs=dict(zip(names,workers.starmap(fit,[(n,codes) for n in names])))
    if '--extend' in sys.argv:save('extra',programs)
    else:save('base',dict(programs=programs,arcs=codes.tolist(),alphabetClasses=pool))
if __name__=='__main__':main()
