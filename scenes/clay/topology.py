"""Pixel diagnostics. No neural features, scoring labels or reference images
are used by the generator. Evaluate final 1024 px outputs before reduction."""
from pathlib import Path
import hashlib,json
from build import packed
import numpy as np
import cv2
from prompts import manifest

def main():
    cv2.setNumThreads(1)
    data=manifest()
    with packed('archive') as a:
        hashes={k:h for h,k in (line.decode().split() for line in a.extractfile('hashes.txt'))}
        handles={r['key']:o for r in map(json.loads,a.extractfile('traces.jsonl')) if r['method']=='contact'
                 for o in r['program']['objects'] if o['kind']=='part' and o['term']=='handle'}
    def read(key):
        raw=(Path('out')/key).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==hashes[key]
        return cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    # Bright paper bounded by a dark ring. A near-white painted area can
    # be mistaken for paper. Only compare methods using the same background.
    def hole(img,o):
        x,y=np.rint(o['xy']).astype(int)
        paths=[pt for op in o['ops'] for pt in [op['from']]+[v['to'] for v in op['arcs']]]
        w,h=np.ceil(np.ptp(paths,axis=0)*o['scale']*.61).astype(int)
        crop=img[max(0,y-h):y+h,max(0,x-w):x+w]
        mask=(crop.min(axis=2)>184)&(crop.max(axis=2)-crop.min(axis=2)<54)
        n,lab,stats,centers=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        H,W=mask.shape
        areas=[a for l,t,b,d,a in stats[1:] if l>0 and t>0 and l+b<W and t+d<H]
        return round(float(max(areas,default=0)/mask.size),6)
    findings={}; groups={}
    for method in ['contact','hollow','structure','light','clay','reference']:
        rows=[];feat=[];keys=[]
        for p in data:
            for j in (0,1):
                k=f"{p['index']:02d}-{j}"
                im=read(method+'/'+k+'.png')
                if k in handles and method!='reference':
                    rows.append(dict(key=k,opening=hole(im,handles[k])))
                # Common low-frequency RGB descriptor for near-copy screening.
                v=cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)/255
                feat.append(v.ravel())
                keys.append(k)
        x=np.stack(feat)
        # Root mean square pixel difference. Suppress the other seed and
        # every alternative wording of the same controlled host.
        i=np.sum(x*x,axis=1)
        d=np.sqrt(np.maximum(0,i[None,:]+i[:,None]-2*(x@x.T))/x.shape[1])
        block=np.repeat([p.get('host',p['index']) for p in data],2)
        within=d[np.arange(len(d)),np.arange(len(d))^1]
        d[block[:,None]==block[None,:]]=np.inf
        nn=np.argmin(d,axis=1)
        near=d[np.arange(len(d)),nn]
        findings[method]=dict(holes=sum(r['opening']>=.05 for r in rows),n=len(rows),details=rows,
          seed_median=float(np.median(within)),nearest_median=float(np.median(near)),
          nearest_under_01=int((near<.01).sum()),closest=[
          dict(key=keys[q],neighbor=keys[nn[q]],distance=float(near[q])) for q in np.argsort(near)[:12]])
        print(method,findings[method]['holes'],len(rows),round(float(np.median(near)),4),flush=True)
    Path('pixels.json').write_text(json.dumps(findings,indent=2)+'\n')
if __name__=='__main__':main()
