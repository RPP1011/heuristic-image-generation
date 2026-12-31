"""Learn an editable graph of recurring curves from monochrome rasters."""
import json
import sys
from time import perf_counter

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree


from .fetch import CACHE, OUT


def raster(drawing):
    # Only this input adapter sees the pen trajectories.
    img = np.zeros((256,256), np.uint8)
    for stroke in drawing:
        pts = np.array(stroke, np.int32).T.copy()
        if len(pts) < 2:
            cv.circle(img, pts[0], 2, 255, -1)
        else:
            cv.polylines(img, [pts], False, 255, 4, cv.LINE_AA)
    return img


# Zhang-Suen thinning. Encode the eight neighboring pixels clockwise.
KERNEL=np.float32([[128,1,2],[64,0,4],[32,16,8]])
def rules():
    v=((np.arange(256)[:,None] >> np.arange(8)) & 1).astype(bool)
    n,e,s,w=v[:,::2].T
    crossings=(v & ~np.roll(v,1,axis=1)).sum(1)
    remove=(crossings==1)&(v.sum(1)>=2)&(v.sum(1)<=6)
    return [np.uint8(~(remove & ~((n&e&s)|(e&s&w)))),
            np.uint8(~(remove & ~((n&e&w)|(n&s&w))))]

LUT=rules()

def skeletonize(binary):
    a=binary.astype("uint8")
    for _ in range(32):
        count=cv.countNonZero(a)
        for lut in LUT:
            codes=cv.filter2D(a,-1,KERNEL,borderType=cv.BORDER_CONSTANT)
            a &= cv.LUT(codes,lut)
        if cv.countNonZero(a)==count:
            break
    return a


def paths(img):
    """Trace digital edges between tips/junctions. Preserve independent closed loops."""
    thin = skeletonize(img >= 128)
    nodes = {tuple(map(int,v)) for v in np.argwhere(thin)}
    neighbors = {}
    for y,x in sorted(nodes):
        neighbors[y,x] = [(y+i,x+j) for i,j in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1))
                          if (y+i,x+j) in nodes and not (i*j and ((y+i,x) in nodes or (y,x+j) in nodes))]
    visited = set()
    branches = []
    for a0 in sorted(neighbors,key=lambda n:len(neighbors[n])==2):
        for b0 in neighbors[a0]:
            if (a0,b0) in visited:
                continue
            a,b = a0,b0
            path = [a]
            while (a,b) not in visited:
                visited.update([(a,b),(b,a)])
                path.append(b)
                if len(neighbors[b])!=2:
                    break
                c,d = neighbors[b]
                a,b = b, c if d==a else d
            if len(path)<6:
                continue
            p = np.array(path, np.float32)[:,::-1].copy()
            p = cv.approxPolyDP(p,1.25,False).reshape(-1,2)
            if len(p)<2:
                continue
            t = np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
            ts = np.linspace(0,t[-1],max(3,1+round(t[-1]/5)))
            line = np.array([np.interp(ts,t,v) for v in p.T]).T
            # Long paths without junctions have several locally matchable arcs.
            turns = np.diff(line,axis=0)
            turns /= np.maximum(1e-6,np.linalg.norm(turns,axis=1)[:,None])
            corners = np.flatnonzero((turns[:-1]*turns[1:]).sum(1)<.61)+1
            cuts = [0]
            for i in corners:
                if i-cuts[-1]>=4 and len(line)-1-i>=4:
                    cuts.append(i)
            cuts.append(len(line)-1)
            for start,end in zip(cuts,cuts[1:]):
                breaks = np.rint(np.linspace(start,end,2+(end-start)//22)).astype(int)
                branches.extend(line[u:v+1] for u,v in zip(breaks,breaks[1:]))
    return branches


def descriptor(rows):
    features=[]
    for line in rows:
        tangent=np.gradient(line,axis=0)
        a=np.arctan2(tangent[:,1],tangent[:,0])*2
        features.append(np.column_stack((line,12*np.cos(a),12*np.sin(a))))
    return np.vstack(features)


def reflect(points):
    q=points.copy()
    q[:,0]=255-q[:,0]
    q[:,3]*=-1
    return q


def choose(frames):
    """Select a graph whose local arcs jointly reappear across training examples."""
    # At most 145 oriented sites per drawing for the screening step.
    sites=[d[np.linspace(0,len(d)-1,min(len(d),145)).astype(int)] for d in frames]
    all_sites=np.vstack(sites)
    indices=np.cumsum([0]+[len(v) for v in sites])
    pairs=[]
    for s in sites:
        tr=cKDTree(s)
        dst=[tr.query(q,distance_upper_bound=48)[0] for q in (all_sites,reflect(all_sites))]
        vals=np.exp(-.5*(np.stack(dst)/19)**2)
        pairs.append(np.add.reduceat(vals,indices[:-1],axis=1)/np.diff(indices))
    agreement=np.stack(pairs,axis=1)
    both=(agreement+agreement.transpose(0,2,1))*.5
    best=both.max(0)
    np.fill_diagonal(best,0)
    top=np.sort(best,axis=1)[:,::-1]
    # Degenerate fragments and unusually dense scribbles are poor graph scaffolds.
    mass=np.array(list(map(len,frames)))
    score=.65*top[:,:12].mean(1)+.35*top[:,:30].mean(1)
    score-=.08*np.abs(np.log(mass/np.median(mass)/1.2))
    i=int(score.argmax())
    return i, np.argsort(-np.where(np.arange(len(frames))==i,-np.inf,best[i])), both[1,i]>both[0,i]


def infer(images):
    graphs={i:p for i,img in enumerate(images) if (p:=paths(img))}
    ids=list(graphs)
    frames=[descriptor(p) for p in graphs.values()]
    anchor,order,flipped=choose(frames)
    coords=frames[anchor]
    lines=graphs[ids[anchor]]
    sizes=list(map(len,lines))
    offsets=np.cumsum([0]+sizes)
    # Match full-resolution oriented arcs against independent drawings. Do
    # not vote with the graph that supplied connectivity.
    voters=order[:18]
    deformations=[]
    errors=[]
    for j in voters:
        other=reflect(frames[j]) if flipped[j] else frames[j]
        kdt=cKDTree(other)
        d,idx=kdt.query(coords)
        dis=other[idx,:2]-coords[:,:2]
        # Locally consistent offsets from neighboring matches regularize
        # ambiguous crossings and prevent a remote point capturing an arc.
        nearby=cKDTree(coords[:,:2]).query(coords[:,:2],k=min(9,len(coords)))[1]
        proposal=coords.copy()
        proposal[:,:2]+=.75*np.median(dis[nearby],axis=1)
        _,idx=kdt.query(proposal)
        deformations.append(other[idx,:2]-coords[:,:2])
        errors.append(np.linalg.norm(other[idx]-coords,axis=1))
    delta=np.stack(deformations)
    dist=np.stack(errors)
    voted=np.zeros_like(coords[:,:2])
    retained=[]
    rejected=0
    for start,stop in zip(offsets,offsets[1:]):
        e=dist[:,start:stop]
        # Require broad coverage of the arc + a coherent displacement.
        spread=delta[:,start:stop].std(axis=1)
        cost=np.mean(e,axis=1)+.5*np.linalg.norm(spread,axis=1)
        good=(cost<32)&((e<32).mean(axis=1)>=.65)
        ix=np.asarray([j for j in np.argsort(cost) if good[j]][:9],int)
        if len(ix)<3:
            rejected+=1
            continue
        ds=delta[ix,start:stop]
        votes=np.exp(-.5*(e[ix]/19)**2)
        # Average only aligned sites, then preserve the matched junctions.
        voted[start:stop]=(votes[:,:,None]*ds).sum(axis=0)/np.maximum(votes.sum(axis=0)[:,None],1e-6)
        retained.append((start,stop,ix))
    if not retained:
        return {"anchor":ids[anchor],"parts":[],"rejected":rejected}
    xy=coords[:,:2]
    neighbors=cKDTree(xy).query_ball_point(xy,11)
    adjusted=xy.copy()
    for i,q in enumerate(neighbors):
        w=np.exp(-np.square(xy[q]-xy[i]).sum(1)/(2*5.2**2))
        adjusted[i]+=np.average(voted[q],axis=0,weights=w)
    parts=[]
    for start,stop,ix in retained:
        p=adjusted[start:stop].clip(0,255).astype("f")
        pts=cv.approxPolyDP(p,1.25,False).reshape(-1,2)
        if len(pts)<2:
            continue
        parts.append(dict(points=np.rint(pts).astype(int).tolist(),
                          sources=[ids[voters[j]] for j in ix],
                          reflected=[bool(flipped[voters[j]]) for j in ix]))
    return {"anchor":ids[anchor],"parts":parts,"rejected":rejected}


def run(dev):
    cv.setNumThreads(1)
    start=perf_counter()
    examples=json.loads((CACHE/("dev.json" if dev else "train.json")).read_bytes())
    output={}
    for word, rows in examples.items():
        output[word]=infer([raster(x) for x in rows])
        if len(output)%8==0:
            print(len(output),round(perf_counter()-start,1),flush=True)
    dest=CACHE/"pixels-dev.json" if dev else OUT/"pixels.json"
    dest.write_text(json.dumps(output,separators=(",",":"))+"\n")
    print("total",round(perf_counter()-start,2))


if __name__=="__main__":
    run("--dev" in sys.argv)
