"""Within-benchmark duplicate check at 32 px, across all images from three sets."""
from manifest import METHODS
from plan import sha,read,save
from pathlib import Path
import cv2 as cv,numpy as np
def report(m):
    im=[];keys=[];hashes=set()
    for g in ('fresh','natural','focus'):
        for k,(digest,_) in sorted(read(g+'_hashes')[m].items()):
            buf=Path(g,m,k+'.png').read_bytes()
            assert sha(buf)==digest
            hashes.add(digest)
            pixel=cv.imdecode(np.frombuffer(buf,np.uint8),cv.IMREAD_COLOR)
            im.append(cv.resize(pixel,(32,32),interpolation=cv.INTER_AREA).ravel())
            keys.append(g+'/'+k)
    x=np.array(im,dtype='float64')/255
    sq=(x*x).sum(1)
    dist=np.sqrt(np.maximum(0,(sq[:,None]+sq[None,:]-2*x@x.T)/x.shape[1]))
    np.fill_diagonal(dist,np.inf)
    i,j=np.unravel_index(np.argmin(dist),dist.shape)
    return dict(n=len(keys),unique=len(hashes),nearest=np.percentile(dist.min(1),[0,10,50]).round(6).tolist(),
                closest_pair=[keys[i],keys[j]],near_pairs=int((dist<.05).sum()//2))
if __name__=='__main__':save('repeat',{m:report(m) for m in METHODS})
