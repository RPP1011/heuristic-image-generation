"""Construct color-connected parts independently before any cross-photo operation."""
import cv2
import numpy as np
from scipy.spatial.distance import cdist

from .data import SIZE


def perimeter(binary, tolerance):
    curves,_ = cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not curves:
        return []
    c = max(curves,key=cv2.contourArea)
    pts = cv2.approxPolyDP(c,tolerance,True).reshape(-1,2)
    return pts.tolist() if len(pts)>=3 else []


def describe(binary, rgb, area):
    x,y,w,h = cv2.boundingRect(binary)
    crop = binary[y:y+h,x:x+w]
    shape = cv2.resize(crop.astype("f"),(5,5),interpolation=cv2.INTER_AREA)
    contours = perimeter(binary,0.94)
    if not contours:
        return None
    rows,cols = np.nonzero(crop)
    samples = rgb[y+rows,x+cols].astype("f")
    color = samples.mean(0)
    # Regions keep a low-order light field, never a texture or image patch.
    gradient = np.zeros(3)
    if h>=5:
        relative = (rows-rows.mean())/h
        gradient = (relative @ samples)/(relative @ relative+2)
    return dict(
        points=contours, box=[x,y,w,h], area=int(area),
        center=[float(x+cols.mean()),float(y+rows.mean())],
        rgb=np.round(color).astype(int).tolist(),
        down=np.clip(gradient,-72,72).round().astype(int).tolist(),
        shape=shape.ravel().round(2).tolist(),
    )


def extract(rgb, mask):
    assert rgb.shape==(SIZE,SIZE,3) and mask.sum()>0
    rgb = cv2.bilateralFilter(rgb,5,28,2)
    lab = cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    pixels = lab[mask>0].astype("f")
    sample = np.ascontiguousarray(pixels[::3])
    cv2.setRNGSeed(17)
    k = min(11,len(sample))
    _,_,centers = cv2.kmeans(sample,k,None,(3,12,0.2),1,cv2.KMEANS_PP_CENTERS)
    classes = np.zeros_like(mask)
    classes[mask>0] = cdist(pixels,centers,"sqeuclidean").argmin(1)+1
    classes = cv2.medianBlur(classes,3)
    classes[mask==0] = 0
    candidates = []
    for i in range(1,k+1):
        n,labels,boxes,_ = cv2.connectedComponentsWithStats((classes==i).astype("uint8"))
        for j in range(1,n):
            area = int(boxes[j,4])
            if area>=18:
                candidates.append((area,labels,j))
    regions=[]
    for area,labels,j in sorted(candidates, key=lambda q:-q[0])[:36]:
        p = describe((labels==j).astype("uint8"),rgb,area)
        if p:
            regions.append(p)
    root=describe(mask,rgb,mask.sum())
    assert root
    return dict(root=root, regions=regions)


def features(region, reverse=False):
    x,y=region["center"]
    _,_,w,h=region["box"]
    shape=np.asarray(region["shape"]).reshape(5,5)
    if reverse:
        shape=shape[:,::-1]
        x=SIZE-1-x
    rgb=np.asarray(region["rgb"],float)
    return np.r_[x/40,y/40, np.log(w)/1.2,np.log(h)/1.2,
                 np.log(region["area"])/1.7,rgb/125,shape.ravel()/3.0]


def descriptors(parts,reverse=False):
    return np.asarray([features(p,reverse) for p in parts],float).reshape(-1,33)
