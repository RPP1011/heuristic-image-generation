"""Associate image-specific regions, then estimate an editable local shape for each."""
import json
import time
from collections import Counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .data import OUT, WORDS, SIZE, BACKGROUND
from .regions import descriptors, perimeter

LIMIT=2.25


def assignment(a,b):
    """One-to-one assignment with a rejection radius. No test information."""
    dist=cdist(a,b,"sqeuclidean")
    i,j=linear_sum_assignment(np.minimum(dist,LIMIT))
    keep=dist[i,j]<LIMIT
    return i[keep],j[keep],dist[i[keep],j[keep]]


def align(a,b,weights):
    best=None
    for flip,features in enumerate(b):
        i,j,d=assignment(a,features)
        score=float((weights[i]*(1-d/LIMIT)).sum())
        if best is None or score>best[0]:
            best=(score,i,j,d,bool(flip))
    return best


def specificity(banks):
    """Within-fit evidence from other photos, discounted by generic neighbors."""
    rows=[]
    labels=[]
    ids=[]
    for w in WORDS:
        for obs in banks[w]:
            root=obs["root"]
            colors=np.array([r["rgb"] for r in obs["regions"]],float).reshape(-1,3)
            area=[r["area"] for r in obs["regions"]]
            hist=np.histogramdd(colors,bins=5,range=[(0,256)]*3,weights=area)[0].ravel()
            hist=np.sqrt(hist/max(1,hist.sum()))
            _,_,width,height=root["box"]
            shape=np.array(root["shape"]).reshape(5,5)
            feature=np.r_[np.log(width),np.log(height),np.asarray(root["rgb"])/170,
                          (shape+shape[:,::-1]).ravel()/8,hist]
            rows.append(feature)
            labels.append(w)
            ids.append(obs["id"])
    labels=np.array(labels)
    ids=np.array(ids)
    dist=cdist(rows,rows,"euclidean")
    for w in WORDS:
        for obs,i in zip(banks[w],np.where(labels==w)[0]):
            eligible=ids!=ids[i]
            same=np.sort(dist[i,eligible & (labels==w)])[:4].mean()
            other=np.sort(dist[i,eligible & (labels!=w)])[:100].mean()
            obs["specificity"]=float(np.clip(other-same,-0.5,0.5))


def matches(bank):
    desc=[(descriptors(b["regions"]),descriptors(b["regions"],True)) for b in bank]
    scores=[]
    assignments=[]
    for k,a in enumerate(bank):
        parts=a["regions"]
        area=np.array([v["area"] for v in parts])
        weights=area**0.65/max(1,(area**0.65).sum())
        links=[align(desc[k][0],features,weights) if j!=k else None
               for j,features in enumerate(desc)]
        assignments.append(links)
        consensus=np.mean([row[0] for row in links if row is not None])
        # Favor a coherent multi-region example with informative chromatic
        # boundaries. Flat closeups and very fragmented backgrounds score less.
        colors=np.array([v["rgb"] for v in parts])
        contrast=min(1,colors.std(0).mean()/60) if len(parts)>1 else 0
        coverage=min(1,float(area.sum()/a["root"]["area"]))
        diversity=min(1,len(parts)/24)
        border=np.array(a["root"]["points"])
        clipped=np.any((border<2)|(border>157))
        score=(0.48*consensus+0.18*contrast+0.17*coverage+0.14*diversity
               +0.23*a["specificity"]-0.08*clipped)
        scores.append(score)
    k=int(np.argmax(scores))
    anchor=bank[k]
    peers=[[] for _ in anchor["regions"]]
    for b,link in zip(bank,assignments[k]):
        if link is None:
            continue
        _,indices,other,dists,flip=link
        for i,j,d in zip(indices,other,dists):
            peers[i].append((float(d),b["id"],flip,int(j),b["regions"][j]))
    silhouettes=[(-link[0],b["id"],link[-1],-1,b["root"])
                 for b,link in zip(bank,assignments[k]) if link is not None]
    return anchor,peers,float(scores[k]),silhouettes


def center(part,flip):
    x,y=part["center"]
    return np.array([SIZE-1-x if flip else x,y])


def field(part,flip):
    """Compare contours after registration in the bounding frame of each part."""
    x,y,w,h=part["box"]
    uv=(np.asarray(part["points"])-[x,y])/np.maximum([w-1,h-1],1)
    mask=np.zeros((72,72),"uint8")
    cv2.fillPoly(mask,[np.rint(4+uv*63).astype("int32")],1)
    dist=cv2.distanceTransform(mask,cv2.DIST_L2,3)-cv2.distanceTransform(1-mask,cv2.DIST_L2,3)
    result=np.clip(dist,-5,5)
    return result[:,::-1] if flip else result


def synthesize(anchor,neighbors):
    """Keep the common pose. Fuse matched regional shapes, centers and tones."""
    neighbors=sorted(neighbors)[:6]
    pts=np.asarray(anchor["points"],float)
    rgb=np.array(anchor["rgb"],float)
    down=np.array(anchor["down"],float)
    if neighbors:
        others=[part for _,_,_,_,part in neighbors]
        target=np.mean([field(part,flip) for _,_,flip,_,part in neighbors],axis=0)
        combined=0.60*field(anchor,False)+0.40*target
        outline=perimeter((combined>=0).astype("uint8"),0.93)
        x,y,w,h=anchor["box"]
        if outline:
            pts=[x,y]+(np.array(outline)-4)/63*[w-1,h-1]
        # Keep adjacent components in register. Bound drift in scene units.
        center_mean=np.median([center(v,f) for _,_,f,_,v in neighbors],axis=0)
        pts+=np.clip(0.14*(center_mean-center(anchor,False)),-1.75,1.75)
        rgb=0.73*rgb+0.27*np.median([v["rgb"] for v in others],axis=0)
        down=0.65*down+0.35*np.mean([v["down"] for v in others],axis=0)
    # The same contrast expansion is used for the matched and control scenes.
    rgb=np.clip(1.13*(rgb-128)+128,12,244)
    xy=pts.mean(0)
    return dict(pivot=xy.round(2).tolist(),path=(pts-xy).round(2).tolist(),
                rgb=rgb.round().astype(int).tolist(),down=down.round().astype(int).tolist(),
                matches=[[uid,j,flip,round(d,3)] for d,uid,flip,j,_ in neighbors])


def attach(parts,anchor):
    """Bind to a larger nearby component only for repeatable relative positions."""
    occurrences=[]
    for v,p in zip(parts,anchor["regions"]):
        delta=np.array(v["pivot"])-p["center"]
        occ={uid:center(q,flip)+delta for _,uid,flip,j,q in v.pop("links")}
        occurrences.append(occ)
    for i,v in enumerate(parts):
        here=np.array(v["pivot"])
        v["parent"]="subject"
        closest=SIZE
        for j in range(i):
            offset=here-parts[j]["pivot"]
            dist=np.linalg.norm(offset)
            if dist>=min(closest,52):
                continue
            common=occurrences[i].keys() & occurrences[j].keys()
            evidence=sum(np.linalg.norm(occurrences[i][u]-occurrences[j][u]-offset)<18 for u in common)
            if evidence>=2 and evidence>=0.5*len(common):
                closest=dist
                v.update(parent=f"part_{j+1}",offset=offset.round(2).tolist(),agree=int(evidence))


def assemble(bank,average):
    anchor,neighbors,score,silhouettes=matches(bank)
    parts=[]
    for ref,links in zip(anchor["regions"],neighbors):
        q=synthesize(ref,links)
        q["links"]=links
        q["support"]=1+len(links)
        parts.append(q)
    attach(parts,anchor)
    control=[synthesize(v,[]) for v in average["regions"]]
    for v in control:
        v["parent"]="subject"
    return dict(ids=[v["id"] for v in bank], anchor=anchor["id"],quality=round(score,4),
                full=dict(root=synthesize(anchor["root"],silhouettes),parts=parts),
                alone=dict(root=synthesize(anchor["root"],[]),parts=[synthesize(v,[]) for v in anchor["regions"]]),
                average=dict(root=synthesize(average["root"],[]),parts=control))


def fit(banks,averages,elapsed):
    start=time.monotonic()
    programs={}
    specificity(banks)
    for i,w in enumerate(WORDS):
        programs[w]=assemble(banks[w],averages[w])
        if i%10==0:
            print("assembled",i+1,flush=True)
    fit_s=round(time.monotonic()-start,2)
    out=dict(words=WORDS, size=SIZE, background=BACKGROUND, programs=programs,
             extract_s=round(elapsed,2),fit_s=fit_s,
             counts=dict(Counter(v["support"] for q in programs.values() for v in q["full"]["parts"])))
    (OUT/"programs.json").write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")
    print("assembly seconds",fit_s,flush=True)
    return out
