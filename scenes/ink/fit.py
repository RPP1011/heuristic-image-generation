"""Choose complete pen drawings by class contrast and region topology. No images or neural scores."""
from pathlib import Path
import json,sys,hashlib,gzip,io
import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor

def feature(lines):
    x=np.zeros((64,64),np.uint8)
    cv2.polylines(x,[np.rint(a*.23+2).astype(np.int32) for a in lines],False,255,2)
    y=cv2.morphologyEx(x,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(255-y)
    faces=int(np.sum(stats[2:,4]>=16))
    islands=cv2.connectedComponents(y)[0]-1
    blur=cv2.GaussianBlur(x,(9,9),2)
    a=cv2.resize(blur,(16,16),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return a/max(1,np.linalg.norm(a)),faces,islands

def prepare(name):
    from fetch import fetch
    key,h=fetch(name)
    if manifest[key]!=h:raise ValueError(name)
    rows=[]
    for j,raw in enumerate(json.loads(Path('drawings',name+'.json').read_text())):
        paths=[np.column_stack(s).astype(np.float32) for s in raw if len(s[0])>1]
        if not 1<=len(paths)<=42:continue
        points=np.concatenate(paths)
        span=np.ptp(points,axis=0)
        if max(span)<120:continue
        center=(points.min(0)+points.max(0))/2
        paths=[(p-center)*228/max(span)+128 for p in paths]
        a,faces,islands=feature(paths)
        rows.append((j,a,faces,islands,paths))
    return rows

def fit(rows,centers,i):
    a=np.stack([r[1] for r in rows])
    sim=a@a.T
    neighborhood=np.sort(sim,axis=1)[:,-20:-1].mean(1)
    other=a@centers.T
    other[:,i]=-2
    contrast=other.max(1)
    faces=np.array([r[2] for r in rows])
    islands=np.array([r[3] for r in rows])
    score=neighborhood-.52*contrast+.040*np.log1p(np.minimum(faces,10))-.017*np.minimum(islands-1,6)
    picks=[]
    for t in range(4):
        adjusted=score.copy()
        if picks:adjusted-=.19*sim[:,picks].max(1)
        adjusted[picks]=-10
        picks.append(int(np.argmax(adjusted)))
    return [dict(id=rows[k][0],support=round(float(neighborhood[k]),4),
                 negative=round(float(contrast[k]),4),faces=int(faces[k]),
                 lines=[np.rint(p).astype(int).tolist() for p in rows[k][-1]]) for k in picks]

def save(data):
    buf=io.BytesIO()
    with gzip.GzipFile(fileobj=buf,mode='wb',mtime=0) as f:
        f.write(json.dumps(data,separators=(',',':'),sort_keys=True).encode())
    blob=buf.getvalue()
    root=Path('atlas');root.mkdir(exist_ok=True)
    for j,pos in enumerate(range(0,len(blob),465000)):
        (root/f'v{j:02d}.chunk').write_bytes(blob[pos:pos+465000])
    print(len(blob),hashlib.sha256(blob).hexdigest(),'DONE')

if __name__=='__main__':
    cv2.setNumThreads(1)
    sys.path.insert(0,str(Path('../strokes').resolve()))
    manifest=json.loads(Path('../strokes/data_hashes.json').read_text())['vectors']
    Path('drawings').mkdir(exist_ok=True)
    names=sorted(manifest)
    assert len(names)==345
    with ThreadPoolExecutor(8) as pool:
        rows=[]
        for i,r in enumerate(pool.map(prepare,names)):
            if i%50==0:print(i,names[i],flush=True)
            rows.append(r)
    centers=np.stack([np.mean([p[1] for p in r],axis=0) for r in rows])
    centers/=np.linalg.norm(centers,axis=1,keepdims=True)
    save({name:fit(rows[i],centers,i) for i,name in enumerate(names)})
