"""Data access from the frozen discovery branch, no annotations."""
from pathlib import Path
import cv2,numpy as np,json,hashlib
from functools import lru_cache
cv2.setNumThreads(1)
R=Path('round6')
F=Path('round5')
manifest=json.loads((F/'manifest.json').read_text())
splits=list(manifest)
@lru_cache(None)
def boxes(split):return np.load(F/'work'/(split+'_boxes.npy'))
@lru_cache(None)
def assignments(split):
    with np.load(F/'context'/(split+'.npz')) as a:return a['ids'],a['scores']
@lru_cache(maxsize=32)
def photo(split,j):
    path=Path('photos')/f'{manifest[split][j]}.jpg'
    a=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
    assert a is not None,path
    return a
def ids104(split):
    v=assignments(split)[0]
    return np.flatnonzero(v==104)
def fullpairs(split):
    ii=ids104(split);b=boxes(split);v=assignments(split)[1]
    found=[]
    for q in np.split(ii,np.flatnonzero(np.diff(b[ii,0]))+1):
        for j,a in enumerate(q):
            for h in q[j+1:]:
                if np.linalg.norm(b[a,1:3]-b[h,1:3])>.55*(b[a,3]+b[h,3]):
                    found.append([a,h])
    return np.array(found)
def render_pair(u,coords,N=150,pad=.42,blank=False):
    a,b=coords[1:4],coords[4:7]
    # Normalize orientation, allowing even steep rotations. The pair defines a local frame.
    dx,dy=(b[:2]-a[:2]).astype('d')
    if dx<0:dx=-dx;dy=-dy
    f=(1+2*pad)/N
    cx,cy=(a[:2]+b[:2])/2
    off=(N-1)/2
    M=np.array([[dx*f,-dy*f,cx-off*f*(dx-dy)],[dy*f,dx*f,cy-off*f*(dy+dx)]])
    v=cv2.warpAffine(u,M,(N,N),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    if blank:
        y,x=np.mgrid[:N,:N]-off
        v[(np.minimum((x-1/(2*f))**2,(x+1/(2*f))**2)+y*y)<(.14*N)**2]=127
    return v
def coordinates(split,idx):
    b=boxes(split)
    return np.column_stack([b[idx[:,0]],b[idx[:,1],1:]])
