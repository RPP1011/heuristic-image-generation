"""How closely do the generated paths follow an original sketch? Geometry only."""
from pathlib import Path
import cv2,json,numpy as np,hashlib
from build import packed,read
from prompts import HELD

def feature(paths):
    p=np.concatenate(paths)
    span=np.ptp(p,axis=0)
    center=(p.min(0)+p.max(0))/2
    scale=42/max(1,max(span))
    raster=np.zeros((48,48),np.uint8)
    pts=[np.rint(23.5+(line-center)*scale).astype(np.int32) for line in paths]
    cv2.polylines(raster,pts,False,255,1,cv2.LINE_AA)
    v=cv2.GaussianBlur(raster,(5,5),.82).astype(np.float32).ravel()
    return v/max(1,np.linalg.norm(v))

def recover(o,arcs):
    paths=[]
    for op in o['ops']:
        a=np.array(op['from'])
        line=[a]
        for item in op['arcs']:
            b=np.array(item['to'])
            dx,dy=b-a
            controls=np.array(arcs[item['bend']]).reshape(-1,2)@np.array([[dx,dy],[-dy,dx]])+a
            for h,k in zip(controls,[*controls[1:],b]):
                end=(h+k)/2
                start=line[-1]
                line.extend((1-t)**2*start+2*t*(1-t)*h+t*t*end for t in [.25,.5,.75,1.])
            line.append(b)
            a=b
        paths.append(np.stack(line))
    return paths

def main():
    cv2.setNumThreads(1)
    arcs=read('base')['arcs']
    with packed('archive') as a:
        traces=[r for r in map(json.loads,a.extractfile('traces.jsonl')) if r['method'] in ('transfer','support')]
    meta=[];q=[]
    for r in traces:
        for i,o in enumerate(r['program']['objects']):
            q.append(feature(recover(o,arcs)))
            meta.append(dict(key=r['key'],method=r['method'],slot=i,name=o['name'],anchor=o['fit'][0]))
    q=np.stack(q)
    signatures=json.loads(Path('data_hashes.json').read_text())['vectors']
    data=[];lookup=[]
    names=sorted(set(signatures)-set(HELD))+sorted(HELD)
    for name in names:
        raw=Path('drawings',name+'.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==signatures[name]
        for j,drawing in enumerate(json.loads(raw)):
            lookup.append((name,j))
            lines=[np.array(s,float).T for s in drawing if len(s[0])]
            data.append(feature(lines) if lines else np.zeros(2304,np.float32))
    assert len(data)==345*192
    x=np.stack(data)
    index={k:i for i,k in enumerate(lookup)}
    for a in range(0,len(q),32):
        scores=q[a:a+32]@x.T
        for j,z in enumerate(scores):
            r=meta[a+j];limit=321*192 if r['method']=='transfer' else len(x)
            i=int(z[:limit].argmax())
            r.update(nearest=lookup[i],cosine=round(float(z[i]),6),anchor_cosine=round(float(z[index[r['name'],r['anchor']]]),6))
    Path('neighbors.json').write_text(json.dumps(meta,separators=(',',':'))+'\n')
    print('screened',len(meta),'program layers')
if __name__=='__main__':main()
