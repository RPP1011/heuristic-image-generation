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
    def read(key):
        raw=(Path('out')/key).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==hashes[key]
        return cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    findings={}
    for method in ['compose','mask','mean','natural','fusion','reference']:
        feat=[];keys=[]
        for p in data:
            for j in (0,1):
                k=f"{p['index']:02d}-{j}"
                im=read(method+'/'+k+'.png')
                # Common low-frequency RGB descriptor for near-copy screening.
                v=cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)/255
                feat.append(v.ravel())
                keys.append(k)
        x=np.stack(feat)
        # Root mean square pixel difference. Exclude both seeds of this prompt.
        i=np.sum(x*x,axis=1)
        d=np.sqrt(np.maximum(0,i[None,:]+i[:,None]-2*(x@x.T))/x.shape[1])
        block=np.repeat(np.arange(len(data)),2)
        within=d[np.arange(len(d)),np.arange(len(d))^1]
        d[block[:,None]==block[None,:]]=np.inf
        nn=np.argmin(d,axis=1)
        near=d[np.arange(len(d)),nn]
        findings[method]=dict(
          seed_median=float(np.median(within)),nearest_median=float(np.median(near)),
          nearest_under_01=int((near<.01).sum()),closest=[
          dict(key=keys[q],neighbor=keys[nn[q]],distance=float(near[q])) for q in np.argsort(near)[:12]])
        print(method,round(float(np.median(near)),4),flush=True)
    Path('pixels.json').write_text(json.dumps(findings,indent=2)+'\n')
if __name__=='__main__':main()
